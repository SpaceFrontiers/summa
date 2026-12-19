import { afterEach, expect, test, vi } from "vitest";
import init, { LocalIndex, RemoteIndex } from "../pkg/summa_wasm";
import { InMemoryFS } from "./storage.ts";

const url = "https://example.org";
afterEach(() => vi.unstubAllGlobals());

function serve(storage: InMemoryFS) {
	const reads: [string, number][] = [];
	const server = { reads, truncate: false };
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
			if (server.truncate && path.endsWith(".chunks")) body = body.slice(0, -1);
			reads.push([path, body.byteLength]);
			return reply(new Response(body, { status: range ? 206 : 200 }));
		},
	);
	return server;
}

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
	const server = serve(storage);
	const { reads } = server;
	const paged = new RemoteIndex(url);
	await paged.load();
	expect(paged.num_segments()).toBe(2);
	expect(reads.some(([name]) => name.endsWith(".rowstats"))).toBe(false);
	const norms = () =>
		reads.filter(([name]) => name.endsWith(".chunks")).map(([, n]) => n);
	expect(norms()).toEqual([40, 40]);
	await paged.search("absent", 20);
	expect(norms()).toEqual([40, 40]);
	server.truncate = true;
	await expect(paged.search("key10", 20)).rejects.toBeDefined();
	server.truncate = false;
	reads.length = 0;
	for (const term of ["key10", "common", '"common term"', "extra OR key8999"]) {
		const result = await paged.search(term, 20);
		if (term === "key10") expect(norms()).toEqual([16384]);
		const expected = await local.search(term, 20);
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
	await expect(new RemoteIndex(url).load()).rejects.toBeDefined();
});

test("concurrent offset and structured queries share a multi-field HTTP index", async () => {
	await init();
	const storage = new InMemoryFS();
	const local = await LocalIndex.withStorage(
		storage,
		`index docs {
        field title: text<simple> [indexed, stored]
        field body: text<simple> [indexed, stored]
    }`,
	);
	await local.addDocuments(
		Array.from({ length: 80 }, (_, i) => ({
			title: "a title" + " extra".repeat(i % 3),
			body: "sample" + " word".repeat(i % 10),
		})),
	);
	await local.commit();
	const { reads } = serve(storage);
	const remote = RemoteIndex.with_cache_size(url, 1024 * 1024);
	await remote.load_with_idb_cache();
	expect(
		reads.filter(([name]) => name.endsWith(".chunks")).map(([, n]) => n),
	).toEqual([68]);
	const term = { term: { field: "body", value: "sample" } };
	const request = { query: term, offset: 3, limit: 4, fieldsToLoad: ["title"] };
	const [offset, structured] = await Promise.all([
		remote.search_offset("title:title", 5, 2),
		remote.searchStructured(request),
	]);
	expect(offset.hits).toHaveLength(5);
	expect(structured.hits).toHaveLength(4);
	expect(offset).toEqual(await local.searchOffset("title:title", 5, 2));
	expect(structured).toEqual(await local.searchStructured(request));
	const fusion = {
		query: {
			fusion: {
				fetchLimit: 10,
				queries: [
					{
						name: "title",
						query: { term: { field: "title", value: "title" } },
					},
					{ name: "body", query: term },
				],
			},
		},
		limit: 5,
	};
	const cold = new RemoteIndex(url);
	await cold.load();
	expect(await cold.searchStructured(fusion)).toEqual(
		await local.searchStructured(fusion),
	);
});

test("chunked fields keep the complete map reader", async () => {
	await init();
	const storage = new InMemoryFS();
	const local = await LocalIndex.withStorage(
		storage,
		"index docs { field body: text<simple> [indexed<chunked, token_position>] }",
	);
	await local.addDocument({ body: ["first chunk", "second chunk"] });
	await local.commit();
	const { reads } = serve(storage);
	const remote = new RemoteIndex(url);
	await remote.load();
	expect(
		reads.some(([name, size]) => name.endsWith(".chunks") && size > 40),
	).toBe(true);
	const result = await remote.search("second", 1);
	expect(result.hits).toHaveLength(1);
	expect(result).toEqual(await local.search("second", 1));
});

test("byte norms use the eager decoder and reject invalid codes", async () => {
	await init();
	const storage = new InMemoryFS();
	const local = await LocalIndex.withStorage(
		storage,
		"index docs { field body: text<simple> [indexed] }",
	);
	await local.addDocuments([{ body: "same" }, { body: "same longer" }]);
	await local.commit();
	const path = (await storage.list()).find((name) => name.endsWith(".chunks"))!;
	// The V5 byte encoding represents lengths one and two exactly.
	const bytes = (await storage.get(path))!.slice(0, 42);
	const header = new DataView(bytes);
	header.setUint32(4, 5, true);
	header.setUint32(16, 4, true);
	new Uint8Array(bytes, 40).set([1, 2]);
	await storage.write(path, bytes);
	serve(storage);
	const remote = new RemoteIndex(url);
	await remote.load();
	expect(await remote.search("same", 2)).toEqual(await local.search("same", 2));
	header.setUint8(41, 255);
	await storage.write(path, bytes);
	await expect(new RemoteIndex(url).load()).rejects.toBeDefined();
});

test("immutable first pages preserve exact scores and reject stale or damaged rows", async () => {
	await init();
	const storage = new InMemoryFS();
	const local = await LocalIndex.withStorage(
		storage,
		"index docs { field body: text<simple> [indexed<positions>, stored] }",
	);
	for (let i = 0; i < 2; i++) {
		await local.addDocuments(Array.from({ length: 23 }, (_, j) => ({
			body: "common term" + " extra".repeat(j % 4),
		})));
		await local.commit();
	}
	const { reads } = serve(storage);
	const index = new RemoteIndex(url);
	index.set_compact_metadata(true);
	await index.load();
	index.set_norm_retention(0);
	const generation = new Uint8Array(32).fill(5);
	const row = await index.precompute_first_page("common", generation);
	expect(row.length).toBe(233);
	expect(index.cache_stats().norm_bytes).toBe(0);
	expect(index.first_page_term("Common")).toBe("common");
	for (const q of ["common AND term", '"common term"', "body:common", ""]) {
		expect(index.first_page_term(q)).toBeUndefined();
	}
	for (const n of [1, 7, 20]) {
		const expected = await index.search("common", n);
		reads.length = 0;
		expect(index.read_first_page("Common", n, generation, row)).toEqual(expected);
		expect(reads).toEqual([]);
	}
	expect(() => index.read_first_page("term", 20, generation, row)).toThrow();
	expect(() => index.read_first_page("common", 21, generation, row)).toThrow();
	expect(() => index.read_first_page("common", 20, generation, row.slice(1))).toThrow();
	expect(() => index.read_first_page("common", 20, new Uint8Array(32), row)).toThrow();
	row[232] ^= 1;
	expect(() => index.read_first_page("common", 1, generation, row)).toThrow();
});

test("RemoteIndex warms startup slices without a Window", async () => {
	await init();
	const storage = new InMemoryFS();
	const local = await LocalIndex.withStorage(
		storage,
		"index docs { field body: text<simple> [indexed<positions>, stored] }",
	);
	await local.addDocument({ body: "shared startup cache" });
	await local.commit();
	const { reads } = serve(storage);
	const cold = new RemoteIndex(url);
	await cold.load();
	expect(reads.length).toBeGreaterThan(1);
	const slices = cold.export_cache()!;
	await storage.write("index.slicecache", slices.slice().buffer);
	reads.length = 0;
	const warm = new RemoteIndex(url);
	await warm.load();
	expect(warm.num_docs()).toBe(1);
	expect(reads).toEqual([["index.slicecache", slices.byteLength]]);
	expect(await warm.search("startup", 10)).toEqual(await cold.search("startup", 10));
});

test("exact posting lengths skip scattered page reads only for the requested query", async () => {
	await init();
	const storage = new InMemoryFS();
	const local = await LocalIndex.withStorage(
		storage,
		"index docs { field body: text<simple> [indexed<positions>, stored] }",
	);
	for (let segment = 0; segment < 2; segment++) {
		await local.addDocuments(Array.from({ length: 1000 }, (_, j) => ({
			body: "shared other" + " word".repeat(j % 31 === 0 ? 300 : j % 8),
		})));
		await local.commit();
	}
	const { reads } = serve(storage);
	const index = new RemoteIndex(url);
	await index.load();
	index.set_norm_retention(0);
	const row = await index.precompute_posting_lengths("shared");
	expect(row.length).toBeLessThan(1000);
	const small = await index.precompute_posting_lengths("word");
	await expect(index.precompute_posting_lengths("shared OR word")).rejects.toBeDefined();
	await expect(index.search_with_posting_lengths("other", 20, 0, row)).rejects.toBeDefined();
	await expect(index.search_with_posting_lengths("shared", 20, 0, row.slice(1))).rejects.toBeDefined();
	const corrupt = row.slice();
	corrupt[corrupt.length - 1] ^= 1;
	await expect(index.search_with_posting_lengths("shared", 20, 0, corrupt)).rejects.toBeDefined();
	const cold = new RemoteIndex(url);
	await cold.load();
	reads.length = 0;
	for (const [q, data] of [["Shared", row], ["word", small]] as const) {
		for (const skip of [0, 7]) {
			expect(await cold.search_with_posting_lengths(q, 20, skip, data))
				.toEqual(await local.searchOffset(q, 20, skip));
		}
	}
	expect(reads.filter(([path]) => path.endsWith(".chunks"))).toEqual([]);
	expect(cold.cache_stats().norm_bytes).toBe(0);
	await cold.search("shared", 20);
	expect(reads.some(([path]) => path.endsWith(".chunks"))).toBe(true);
	await local.addDocument({ body: "shared" });
	await local.commit();
	const updated = new RemoteIndex(url);
	await updated.load();
	await expect(updated.search_with_posting_lengths("shared", 20, 0, row)).rejects.toBeDefined();
});
