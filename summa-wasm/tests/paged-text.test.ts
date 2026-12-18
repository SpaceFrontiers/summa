import { expect, test, vi } from "vitest";
import init, {
	LocalIndex,
	PagedRemoteIndex,
	RemoteIndex,
} from "../pkg/summa_wasm";
import { InMemoryFS } from "./storage.ts";

test("paged lengths preserve exact ranking and skip writer statistics", async () => {
	await init();
	const storage = new InMemoryFS();
	const local = await LocalIndex.withStorage(
		storage,
		"index docs { field body: text<simple> [indexed<positions>, stored] }",
	);
	await local.addDocuments(
		Array.from({ length: 9000 }, (_, i) => ({
			body: "common term key" + i + " extra".repeat(i % 8),
		})),
	);
	await local.commit();
	await local.addDocument({ body: "common term secondsegment" });
	await local.commit();
	const reads: [string, number][] = [];
	let truncate = false;
	vi.stubGlobal(
		"fetch",
		async (url: RequestInfo | URL, options?: RequestInit) => {
			const req = new Request(url, options);
			const path = new URL(req.url).pathname.slice(1);
			// Fetch sets Response.url. A synthetic Response starts with an empty URL.
			const reply = (response: Response) =>
				Object.defineProperty(response, "url", { value: req.url });
			const bytes = await storage.get(path);
			if (!bytes) return reply(new Response(null, { status: 404 }));
			if (req.method === "HEAD")
				return reply(
					new Response(null, {
						headers: { "Content-Length": String(bytes.byteLength) },
					}),
				);
			const range = /^bytes=(\d+)-(\d+)$/.exec(req.headers.get("Range") || "");
			let body = range ? bytes.slice(+range[1], +range[2] + 1) : bytes;
			if (truncate && path.endsWith(".chunks")) body = body.slice(0, -1);
			reads.push([path, body.byteLength]);
			return reply(new Response(body, { status: range ? 206 : 200 }));
		},
	);
	try {
		const url = "https://example.org";
		const eager = new RemoteIndex(url);
		await eager.load();
		reads.length = 0;
		const paged = new PagedRemoteIndex(url);
		await paged.load();
		expect(paged.num_segments()).toBe(2);
		expect(reads.some(([name]) => name.endsWith(".rowstats"))).toBe(false);
		const norms = () =>
			reads.filter(([name]) => name.endsWith(".chunks")).map(([, n]) => n);
		expect(norms()).toEqual([40, 40]);
		await paged.search("absent", 20);
		expect(norms()).toEqual([40, 40]);
		truncate = true;
		await expect(paged.search("key10", 20)).rejects.toBeDefined();
		truncate = false;
		reads.length = 0;
		for (const term of [
			"key10",
			"common",
			'"common term"',
			"extra OR key8999",
		]) {
			const result = await paged.search(term, 20);
			if (term === "key10") expect(norms()).toEqual([16384]);
			const expected = await eager.search(term, 20);
			expect(expected.hits.length).toBeGreaterThan(0);
			expect(result).toEqual(expected);
			const hit = result.hits[0].address;
			expect(await paged.get_document(hit.segment_id, hit.doc_id)).toEqual(
				await local.getDocument(hit.segment_id, hit.doc_id),
			);
		}
		expect(reads.some(([name]) => name.endsWith(".rowstats"))).toBe(false);
		const chunks = (await storage.list()).find((name) =>
			name.endsWith(".chunks"),
		)!;
		const bytes = new Uint8Array(await storage.get(chunks));
		bytes[0] ^= 1;
		await storage.write(chunks, bytes.buffer);
		await expect(new PagedRemoteIndex(url).load()).rejects.toBeDefined();
	} finally {
		vi.unstubAllGlobals();
	}
});
