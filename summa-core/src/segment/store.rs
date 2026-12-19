//! Document store with Zstd compression and lazy loading
//!
//! Optimized for static indexes:
//! - Maximum compression level (22) for best compression ratio
//! - Larger block sizes (256KB) for better compression efficiency
//! - Optional trained dictionary support for even better compression
//! - Parallel compression support for faster indexing
//!
//! Writer stores documents in compressed blocks.
//! Reader only loads index into memory, blocks are loaded on-demand.

mod directory;
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use directory::StoreIndex;
#[cfg(feature = "native")]
use std::collections::{BTreeMap, HashMap};
use std::io::{self, Write};
use std::sync::Arc;
#[cfg(feature = "native")]
use std::sync::OnceLock;
#[cfg(feature = "native")]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "native")]
use std::sync::mpsc::{Receiver, Sender, SyncSender};
#[cfg(feature = "native")]
use std::thread::JoinHandle;

use crate::DocId;
use crate::compression::CompressionDict;
#[cfg(feature = "native")]
use crate::compression::CompressionLevel;
use crate::directories::FileHandle;
use crate::dsl::{Document, Schema};
use crate::structures::{BlockCacheKey, BlockCacheNamespace, RetainedBytes, SharedBlockCache};

const STORE_MAGIC: u32 = 0x53544F52; // "STOR"
/// Version 3 widens each document's stored field-value count from u16 to u32.
const STORE_VERSION: u32 = 3;

/// Block size for document store (16KB).
/// Smaller blocks reduce read amplification for single-doc fetches at the
/// cost of slightly worse compression ratio. Zstd dictionary training
/// recovers most of the compression loss.
pub const STORE_BLOCK_SIZE: usize = 16 * 1024;

/// Default dictionary size (4KB is a good balance)
pub const DEFAULT_DICT_SIZE: usize = 4 * 1024;

/// Hard safety bounds for individual on-disk store objects. Writers normally
/// emit ~16 KiB blocks and 4 KiB dictionaries; these generous limits preserve
/// unusually large stored documents while bounding corrupt compressed frames.
const MAX_STORE_BLOCK_BYTES: usize = 256 * 1024 * 1024;
const MAX_STORE_DICTIONARY_BYTES: u64 = 16 * 1024 * 1024;

/// Default compression level for document store
#[cfg(feature = "native")]
const DEFAULT_COMPRESSION_LEVEL: CompressionLevel = CompressionLevel(3);

/// Write block index + footer to a store file.
///
/// Shared by `EagerParallelStoreWriter::finish` and `StoreMerger::finish`.
fn write_store_index_and_footer(
    writer: &mut (impl Write + ?Sized),
    index: &[StoreBlockIndex],
    data_end_offset: u64,
    dict_offset: u64,
    num_docs: u32,
    has_dict: bool,
) -> io::Result<()> {
    writer.write_u32::<LittleEndian>(u32::try_from(index.len()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "too many document store blocks",
        )
    })?)?;
    for entry in index {
        writer.write_u32::<LittleEndian>(entry.first_doc_id)?;
        writer.write_u64::<LittleEndian>(entry.offset)?;
        writer.write_u32::<LittleEndian>(entry.length)?;
        writer.write_u32::<LittleEndian>(entry.num_docs)?;
    }
    writer.write_u64::<LittleEndian>(data_end_offset)?;
    writer.write_u64::<LittleEndian>(dict_offset)?;
    writer.write_u32::<LittleEndian>(num_docs)?;
    writer.write_u32::<LittleEndian>(if has_dict { 1 } else { 0 })?;
    writer.write_u32::<LittleEndian>(STORE_VERSION)?;
    writer.write_u32::<LittleEndian>(STORE_MAGIC)?;
    Ok(())
}

/// Binary document format:
///   num_fields: u32
///   per field: field_id: u16, type_tag: u8, value data
///     0=Text:         len:u32 + utf8
///     1=U64:          u64 LE
///     2=I64:          i64 LE
///     3=F64:          f64 LE
///     4=Bytes:        len:u32 + raw
///     5=SparseVector: count:u32 + count*(u32+f32)
///     6=DenseVector:  count:u32 + count*f32
///     7=Json:         len:u32 + json utf8
pub fn serialize_document(doc: &Document, schema: &Schema) -> io::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(256);
    serialize_document_into(doc, schema, &mut buf)?;
    Ok(buf)
}

/// Serialize a document into a reusable buffer (clears it first).
/// Avoids per-document allocation when called in a loop.
pub fn serialize_document_into(
    doc: &Document,
    schema: &Schema,
    buf: &mut Vec<u8>,
) -> io::Result<()> {
    use crate::dsl::FieldValue;

    buf.clear();

    // Two-pass approach avoids allocating a Vec just to count + iterate stored fields.
    let is_stored = |field: &crate::dsl::Field, value: &FieldValue| -> bool {
        // Dense/binary vectors live in .vectors (LazyFlatVectorData), not in .store
        if matches!(
            value,
            FieldValue::DenseVector(_) | FieldValue::BinaryDenseVector(_)
        ) {
            return false;
        }
        schema.get_field_entry(*field).is_some_and(|e| e.stored)
    };

    let stored_count = doc
        .field_values()
        .iter()
        .filter(|(field, value)| is_stored(field, value))
        .count();

    buf.write_u32::<LittleEndian>(u32::try_from(stored_count).map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidInput, "too many stored field-values")
    })?)?;

    for (field, value) in doc.field_values().iter().filter(|(f, v)| is_stored(f, v)) {
        buf.write_u16::<LittleEndian>(u16::try_from(field.0).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "stored field id exceeds u16")
        })?)?;
        match value {
            FieldValue::Text(s) => {
                buf.push(0);
                let bytes = s.as_bytes();
                buf.write_u32::<LittleEndian>(u32::try_from(bytes.len()).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "stored text is too large")
                })?)?;
                buf.extend_from_slice(bytes);
            }
            FieldValue::U64(v) => {
                buf.push(1);
                buf.write_u64::<LittleEndian>(*v)?;
            }
            FieldValue::I64(v) => {
                buf.push(2);
                buf.write_i64::<LittleEndian>(*v)?;
            }
            FieldValue::F64(v) => {
                buf.push(3);
                buf.write_f64::<LittleEndian>(*v)?;
            }
            FieldValue::Bytes(b) => {
                buf.push(4);
                buf.write_u32::<LittleEndian>(u32::try_from(b.len()).map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "stored byte field is too large",
                    )
                })?)?;
                buf.extend_from_slice(b);
            }
            FieldValue::SparseVector(entries) => {
                buf.push(5);
                buf.write_u32::<LittleEndian>(u32::try_from(entries.len()).map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "stored sparse vector is too large",
                    )
                })?)?;
                for (idx, val) in entries {
                    buf.write_u32::<LittleEndian>(*idx)?;
                    buf.write_f32::<LittleEndian>(*val)?;
                }
            }
            FieldValue::DenseVector(values) => {
                buf.push(6);
                buf.write_u32::<LittleEndian>(u32::try_from(values.len()).map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "stored dense vector is too large",
                    )
                })?)?;
                // Write raw f32 bytes directly
                let byte_slice = unsafe {
                    std::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 4)
                };
                buf.extend_from_slice(byte_slice);
            }
            FieldValue::Json(v) => {
                buf.push(7);
                let json_bytes = serde_json::to_vec(v)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                buf.write_u32::<LittleEndian>(u32::try_from(json_bytes.len()).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "stored JSON is too large")
                })?)?;
                buf.extend_from_slice(&json_bytes);
            }
            FieldValue::BinaryDenseVector(b) => {
                buf.push(8);
                buf.write_u32::<LittleEndian>(u32::try_from(b.len()).map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "stored binary dense vector is too large",
                    )
                })?)?;
                buf.extend_from_slice(b);
            }
        }
    }

    Ok(())
}

/// Compressed block result
#[cfg(feature = "native")]
struct CompressedBlock {
    seq: usize,
    first_doc_id: DocId,
    num_docs: u32,
    compressed: Vec<u8>,
}

#[cfg(feature = "native")]
struct CompressionJob {
    seq: usize,
    first_doc_id: DocId,
    num_docs: u32,
    data: Vec<u8>,
}

#[cfg(feature = "native")]
struct CompressionRequest {
    job: CompressionJob,
    dict: Option<Arc<CompressionDict>>,
    compression_level: CompressionLevel,
    results: Sender<io::Result<CompressedBlock>>,
    cancelled: Arc<AtomicBool>,
}

/// Process-wide fixed-width compression executor.
///
/// Segment builders with the same configured width share one executor. This
/// keeps simultaneous flushes from multiplying `num_threads` by the number of
/// indexing workers while retaining parallel compression across all stores.
#[cfg(feature = "native")]
struct StoreCompressionExecutor {
    jobs: Option<SyncSender<CompressionRequest>>,
    workers: Vec<JoinHandle<()>>,
    num_threads: usize,
}

#[cfg(feature = "native")]
impl StoreCompressionExecutor {
    fn new(num_threads: usize) -> Self {
        let (job_sender, job_receiver) =
            std::sync::mpsc::sync_channel::<CompressionRequest>(num_threads);
        let job_receiver = Arc::new(std::sync::Mutex::new(job_receiver));
        let mut workers = Vec::with_capacity(num_threads);

        for worker_id in 0..num_threads {
            let jobs = Arc::clone(&job_receiver);
            let worker = std::thread::Builder::new()
                .name(format!("summa-store-compress-{num_threads}-{worker_id}"))
                .spawn(move || {
                    loop {
                        // `std::sync::mpsc::Receiver` is single-consumer. Keep
                        // only the receive operation under the mutex; workers
                        // compress independently after taking a request.
                        let request = {
                            let receiver = jobs
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            receiver.recv()
                        };
                        let Ok(request) = request else {
                            break;
                        };
                        let CompressionRequest {
                            job,
                            dict,
                            compression_level,
                            results,
                            cancelled,
                        } = request;
                        if cancelled.load(Ordering::Acquire) {
                            continue;
                        }

                        // Always produce exactly one result for every accepted
                        // job. Without catch_unwind, one unexpected codec panic
                        // would leave the ordered producer waiting forever for
                        // the missing sequence number.
                        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let compressed = if let Some(ref dict) = dict {
                                crate::compression::compress_with_dict(
                                    &job.data,
                                    compression_level,
                                    dict,
                                )
                            } else {
                                crate::compression::compress(&job.data, compression_level)
                            }?;
                            Ok(CompressedBlock {
                                seq: job.seq,
                                first_doc_id: job.first_doc_id,
                                num_docs: job.num_docs,
                                compressed,
                            })
                        }))
                        .unwrap_or_else(|_| {
                            Err(io::Error::other(
                                "document-store compression worker panicked",
                            ))
                        });

                        // A writer can disappear after an earlier I/O error.
                        // Its remaining bounded jobs should not stop the shared
                        // executor from serving other segment builders.
                        if !cancelled.load(Ordering::Acquire) {
                            let _ = results.send(result);
                        }
                    }
                })
                .expect("failed to spawn document-store compression worker");
            workers.push(worker);
        }

        Self {
            jobs: Some(job_sender),
            workers,
            num_threads,
        }
    }
}

#[cfg(feature = "native")]
impl Drop for StoreCompressionExecutor {
    fn drop(&mut self) {
        self.jobs.take();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

#[cfg(feature = "native")]
static STORE_COMPRESSION_EXECUTORS: OnceLock<
    parking_lot::Mutex<HashMap<usize, Arc<StoreCompressionExecutor>>>,
> = OnceLock::new();

#[cfg(feature = "native")]
fn shared_store_compression_executor(num_threads: usize) -> Arc<StoreCompressionExecutor> {
    let num_threads = num_threads.max(1);
    let mut executors = STORE_COMPRESSION_EXECUTORS
        .get_or_init(|| parking_lot::Mutex::new(HashMap::new()))
        .lock();
    if let Some(executor) = executors.get(&num_threads) {
        return Arc::clone(executor);
    }

    let executor = Arc::new(StoreCompressionExecutor::new(num_threads));
    // Keep one process-lifetime owner. A weak-only registry could create a new
    // width-N generation while the previous generation was still joining its
    // N workers after an error, transiently multiplying the promised bound.
    executors.insert(num_threads, Arc::clone(&executor));
    log::info!(
        "[store] process-wide compression pool: {} thread(s)",
        num_threads
    );
    executor
}

/// Per-writer handle into the shared fixed-width compression executor.
///
/// The producer separately limits the number of submitted-but-not-written
/// blocks. The bounded job channel provides backpressure as a second line of
/// defence and prevents a fast store-file scan from creating an unbounded task
/// queue.
#[cfg(feature = "native")]
struct StoreCompressionPool {
    executor: Arc<StoreCompressionExecutor>,
    results: Receiver<io::Result<CompressedBlock>>,
    result_sender: Sender<io::Result<CompressedBlock>>,
    dict: Option<Arc<CompressionDict>>,
    compression_level: CompressionLevel,
    cancelled: Arc<AtomicBool>,
}

#[cfg(feature = "native")]
impl StoreCompressionPool {
    fn new(
        num_threads: usize,
        dict: Option<Arc<CompressionDict>>,
        compression_level: CompressionLevel,
    ) -> Self {
        // A zero-width pool can never make progress. Treat zero as the
        // conservative single-worker setting; the public configuration did
        // not historically reject zero.
        let num_threads = num_threads.max(1);
        let (result_sender, result_receiver) = std::sync::mpsc::channel();

        Self {
            executor: shared_store_compression_executor(num_threads),
            results: result_receiver,
            result_sender,
            dict,
            compression_level,
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    #[inline]
    fn num_threads(&self) -> usize {
        self.executor.num_threads
    }

    fn submit(&self, job: CompressionJob) -> io::Result<()> {
        self.executor
            .jobs
            .as_ref()
            .ok_or_else(|| io::Error::new(io::ErrorKind::BrokenPipe, "compression pool is closed"))?
            .send(CompressionRequest {
                job,
                dict: self.dict.clone(),
                compression_level: self.compression_level,
                results: self.result_sender.clone(),
                cancelled: Arc::clone(&self.cancelled),
            })
            .map_err(|_| {
                io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "document-store compression workers stopped",
                )
            })
    }

    fn receive(&self) -> io::Result<CompressedBlock> {
        self.results.recv().map_err(|_| {
            io::Error::new(
                io::ErrorKind::BrokenPipe,
                "document-store compression result channel closed",
            )
        })?
    }

    fn shutdown(&mut self) -> io::Result<()> {
        // All jobs for this writer have yielded results before the normal
        // finish path reaches here. The process-wide executor stays available
        // to other concurrent segment builders.
        self.cancelled.store(true, Ordering::Release);
        Ok(())
    }
}

#[cfg(feature = "native")]
impl Drop for StoreCompressionPool {
    fn drop(&mut self) {
        // Requests not yet started are skipped by shared workers. A block
        // already inside Zstd completes, but it no longer publishes a result
        // into the abandoned writer's channel.
        self.cancelled.store(true, Ordering::Release);
    }
}

/// Parallel document store writer - compresses blocks immediately when queued
///
/// A fixed number of workers compress blocks while the caller continues
/// accepting documents. Submitted blocks and out-of-order results are bounded,
/// and completed blocks are written continuously in sequence order.
#[cfg(feature = "native")]
pub struct EagerParallelStoreWriter<'a> {
    writer: &'a mut dyn Write,
    block_buffer: Vec<u8>,
    /// Reusable buffer for document serialization (avoids per-doc allocation)
    serialize_buf: Vec<u8>,
    workers: StoreCompressionPool,
    /// Completed blocks waiting for an earlier sequence number.
    ready_blocks: BTreeMap<usize, CompressedBlock>,
    /// Number of submitted jobs whose result has not yet been received.
    pending_results: usize,
    /// Maximum submitted-but-not-written blocks.
    max_in_flight: usize,
    next_seq: usize,
    next_write_seq: usize,
    next_doc_id: DocId,
    block_first_doc: DocId,
    index: Vec<StoreBlockIndex>,
    current_offset: u64,
    dict: Option<Arc<CompressionDict>>,
}

#[cfg(feature = "native")]
impl<'a> EagerParallelStoreWriter<'a> {
    /// Create a new eager parallel store writer
    pub fn new(writer: &'a mut dyn Write, num_threads: usize) -> Self {
        Self::with_compression_level(writer, num_threads, DEFAULT_COMPRESSION_LEVEL)
    }

    /// Create with specific compression level
    pub fn with_compression_level(
        writer: &'a mut dyn Write,
        num_threads: usize,
        compression_level: CompressionLevel,
    ) -> Self {
        Self::with_optional_dict(writer, None, num_threads, compression_level)
    }

    /// Create with dictionary
    pub fn with_dict(writer: &'a mut dyn Write, dict: CompressionDict, num_threads: usize) -> Self {
        Self::with_dict_and_level(writer, dict, num_threads, DEFAULT_COMPRESSION_LEVEL)
    }

    /// Create with dictionary and specific compression level
    pub fn with_dict_and_level(
        writer: &'a mut dyn Write,
        dict: CompressionDict,
        num_threads: usize,
        compression_level: CompressionLevel,
    ) -> Self {
        Self::with_optional_dict(writer, Some(Arc::new(dict)), num_threads, compression_level)
    }

    fn with_optional_dict(
        writer: &'a mut dyn Write,
        dict: Option<Arc<CompressionDict>>,
        num_threads: usize,
        compression_level: CompressionLevel,
    ) -> Self {
        let workers = StoreCompressionPool::new(num_threads, dict.clone(), compression_level);
        // One active block plus one queued block per worker keeps the pool
        // saturated without retaining the complete compressed store.
        let max_in_flight = workers.num_threads().saturating_mul(2).max(1);
        Self {
            writer,
            block_buffer: Vec::with_capacity(STORE_BLOCK_SIZE),
            serialize_buf: Vec::with_capacity(512),
            workers,
            ready_blocks: BTreeMap::new(),
            pending_results: 0,
            max_in_flight,
            next_seq: 0,
            next_write_seq: 0,
            next_doc_id: 0,
            block_first_doc: 0,
            index: Vec::new(),
            current_offset: 0,
            dict,
        }
    }

    pub fn store(&mut self, doc: &Document, schema: &Schema) -> io::Result<DocId> {
        serialize_document_into(doc, schema, &mut self.serialize_buf)?;
        if self.serialize_buf.len() > MAX_STORE_BLOCK_BYTES.saturating_sub(4) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "serialized document exceeds store block limit",
            ));
        }
        let doc_id = self.next_doc_id;
        self.next_doc_id = self
            .next_doc_id
            .checked_add(1)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "document id overflow"))?;
        self.block_buffer
            .write_u32::<LittleEndian>(self.serialize_buf.len() as u32)?;
        self.block_buffer.extend_from_slice(&self.serialize_buf);
        if self.block_buffer.len() >= STORE_BLOCK_SIZE {
            self.queue_compression()?;
        }
        Ok(doc_id)
    }

    /// Store pre-serialized document bytes directly (avoids deserialize+reserialize roundtrip).
    pub fn store_raw(&mut self, doc_bytes: &[u8]) -> io::Result<DocId> {
        if doc_bytes.len() > MAX_STORE_BLOCK_BYTES.saturating_sub(4) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "serialized document exceeds store block limit",
            ));
        }
        let doc_id = self.next_doc_id;
        self.next_doc_id = self
            .next_doc_id
            .checked_add(1)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "document id overflow"))?;

        self.block_buffer
            .write_u32::<LittleEndian>(doc_bytes.len() as u32)?;
        self.block_buffer.extend_from_slice(doc_bytes);

        if self.block_buffer.len() >= STORE_BLOCK_SIZE {
            self.queue_compression()?;
        }

        Ok(doc_id)
    }

    /// Queue the current block and apply ordered backpressure when the bounded
    /// in-flight window is full.
    fn queue_compression(&mut self) -> io::Result<()> {
        if self.block_buffer.is_empty() {
            return Ok(());
        }

        let num_docs = self.next_doc_id - self.block_first_doc;
        let data = std::mem::replace(&mut self.block_buffer, Vec::with_capacity(STORE_BLOCK_SIZE));
        let seq = self.next_seq;
        let first_doc_id = self.block_first_doc;

        self.workers.submit(CompressionJob {
            seq,
            first_doc_id,
            num_docs,
            data,
        })?;
        self.next_seq = self
            .next_seq
            .checked_add(1)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "store block overflow"))?;
        self.pending_results += 1;
        self.block_first_doc = self.next_doc_id;

        while self.outstanding_blocks() >= self.max_in_flight {
            self.receive_and_write_ready()?;
        }

        Ok(())
    }

    #[inline]
    fn outstanding_blocks(&self) -> usize {
        self.next_seq - self.next_write_seq
    }

    fn receive_and_write_ready(&mut self) -> io::Result<()> {
        if self.pending_results == 0 {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "missing document-store compression result",
            ));
        }
        let block = self.workers.receive()?;
        self.pending_results -= 1;
        if block.seq < self.next_write_seq || self.ready_blocks.insert(block.seq, block).is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "duplicate document-store compression result",
            ));
        }
        self.write_ready_blocks()
    }

    fn write_ready_blocks(&mut self) -> io::Result<()> {
        while let Some(block) = self.ready_blocks.remove(&self.next_write_seq) {
            let length = u32::try_from(block.compressed.len()).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "compressed store block too large",
                )
            })?;
            self.writer.write_all(&block.compressed)?;
            self.index.push(StoreBlockIndex {
                first_doc_id: block.first_doc_id,
                offset: self.current_offset,
                length,
                num_docs: block.num_docs,
            });
            self.current_offset = self
                .current_offset
                .checked_add(u64::from(length))
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "store size overflow"))?;
            self.next_write_seq += 1;
        }
        Ok(())
    }

    pub fn finish(mut self) -> io::Result<u32> {
        // Queue any remaining data, then receive and stream every bounded
        // out-of-order result before writing the footer.
        self.queue_compression()?;
        while self.next_write_seq < self.next_seq {
            self.receive_and_write_ready()?;
        }
        debug_assert_eq!(self.pending_results, 0);
        debug_assert!(self.ready_blocks.is_empty());
        self.workers.shutdown()?;

        if self.index.is_empty() {
            write_store_index_and_footer(&mut self.writer, &[], 0, 0, 0, false)?;
            return Ok(0);
        }

        // Write dictionary if present
        let dict_offset = if let Some(ref dict) = self.dict {
            let offset = self.current_offset;
            let dict_bytes = dict.as_bytes();
            self.writer
                .write_u32::<LittleEndian>(dict_bytes.len() as u32)?;
            self.writer.write_all(dict_bytes)?;
            Some(offset)
        } else {
            None
        };

        // Write index + footer
        write_store_index_and_footer(
            &mut self.writer,
            &self.index,
            self.current_offset,
            dict_offset.unwrap_or(0),
            self.next_doc_id,
            self.dict.is_some(),
        )?;

        Ok(self.next_doc_id)
    }
}

/// Block index entry for document store
#[derive(Debug, Clone)]
pub(crate) struct StoreBlockIndex {
    pub(crate) first_doc_id: DocId,
    pub(crate) offset: u64,
    pub(crate) length: u32,
    pub(crate) num_docs: u32,
}

// Exclusive ends suffice because the validated blocks are contiguous.
// Separate columns keep the binary-search keys dense and avoid u64 padding.
#[derive(Default)]
struct BlockDirectory {
    base: (u32, u64),
    docs: Vec<u32>,
    offsets: Vec<u64>,
}

impl BlockDirectory {
    fn block(&self, i: usize) -> StoreBlockIndex {
        let (first_doc_id, offset) = if i == 0 {
            self.base
        } else {
            (self.docs[i - 1], self.offsets[i - 1])
        };
        StoreBlockIndex {
            first_doc_id,
            offset,
            length: (self.offsets[i] - offset) as u32,
            num_docs: self.docs[i] - first_doc_id,
        }
    }

    fn iter(&self) -> impl Iterator<Item = StoreBlockIndex> + '_ {
        (0..self.docs.len()).map(|i| self.block(i))
    }
}

/// Async document store reader - loads blocks on demand
pub struct AsyncStoreReader {
    /// FileHandle for the data portion - fetches ranges on demand
    data_slice: FileHandle,
    index: StoreIndex,
    num_docs: u32,
    /// Optional compression dictionary
    dict: Option<CompressionDict>,
    /// Process-wide byte-bounded block cache.
    cache: Arc<SharedStoreCache>,
    /// Stable directory + segment namespace for shared-cache keys.
    cache_namespace: BlockCacheNamespace,
}

/// Decompressed block with pre-built doc offset table.
///
/// The offset table is built once on decompression: `offsets[i]` is the byte
/// position in `data` where doc `i`'s length prefix starts. This turns the
/// O(n) linear scan per `get()` into O(1) direct indexing.
pub(crate) struct CachedBlock {
    data: Vec<u8>,
    /// Byte offset of each doc's length prefix within `data`.
    /// `offsets.len()` == number of docs in the block.
    offsets: Vec<u32>,
}

impl CachedBlock {
    fn build(data: Vec<u8>, num_docs: u32) -> io::Result<Self> {
        if num_docs as usize > data.len() / 4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "store block document count exceeds block length",
            ));
        }
        let mut offsets = Vec::new();
        offsets.try_reserve_exact(num_docs as usize).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "store block has too many documents",
            )
        })?;
        let mut pos = 0usize;
        for _ in 0..num_docs {
            let length_end = pos.checked_add(4).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "store block offset overflow")
            })?;
            if length_end > data.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "truncated block while building offset table",
                ));
            }
            offsets.push(u32::try_from(pos).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "store block offset exceeds u32")
            })?);
            let doc_len =
                u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
                    as usize;
            pos = length_end.checked_add(doc_len).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "store document length overflow")
            })?;
            if pos > data.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "store document is truncated",
                ));
            }
        }
        if pos != data.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "store block contains trailing data",
            ));
        }
        Ok(Self { data, offsets })
    }

    /// Get doc bytes by index within the block (O(1))
    fn doc_bytes(&self, doc_offset_in_block: u32) -> io::Result<&[u8]> {
        let idx = doc_offset_in_block as usize;
        if idx >= self.offsets.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "doc offset out of range",
            ));
        }
        let start = self.offsets[idx] as usize;
        let data_start = start.checked_add(4).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "store document offset overflow")
        })?;
        if data_start > self.data.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated doc length",
            ));
        }
        let doc_len = u32::from_le_bytes([
            self.data[start],
            self.data[start + 1],
            self.data[start + 2],
            self.data[start + 3],
        ]) as usize;
        let data_end = data_start.checked_add(doc_len).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "store document length overflow")
        })?;
        if data_end > self.data.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "doc data overflow",
            ));
        }
        Ok(&self.data[data_start..data_end])
    }
}

impl RetainedBytes for CachedBlock {
    #[inline]
    fn retained_bytes(&self) -> usize {
        self.data.capacity() + self.offsets.capacity() * std::mem::size_of::<u32>()
    }
}

/// Process-wide byte-bounded cache for decompressed document-store blocks.
///
/// The old cache bounded each segment by an entry count. One large stored
/// body can make a block close to `MAX_STORE_BLOCK_BYTES`, so 32 entries per
/// segment retained up to 2 GiB and multiplied that by segment fan-out.
pub(crate) type SharedStoreCache = SharedBlockCache<CachedBlock>;

impl Drop for AsyncStoreReader {
    fn drop(&mut self) {
        self.cache.unregister(self.cache_namespace);
    }
}

/// Query-local compressed read-ahead; decoded blocks still use SharedStoreCache.
#[derive(Default)]
pub(crate) struct PreparedStoreReads {
    resolved: Vec<StoreBlockIndex>,
    blocks: Vec<(u32, crate::directories::OwnedBytes)>,
}

/// Store-owned block plan; the directory layer executes plans from all segments
/// together under one byte and concurrency budget.
pub(crate) struct StoreReadPlan<'a> {
    resolved: Vec<StoreBlockIndex>,
    data: &'a FileHandle,
    blocks: Vec<(u32, std::ops::Range<u64>)>,
}

impl StoreReadPlan<'_> {
    pub(crate) fn requests(&self) -> impl Iterator<Item = (&FileHandle, std::ops::Range<u64>)> {
        self.blocks
            .iter()
            .map(|(_, range)| (self.data, range.clone()))
    }

    pub(crate) fn complete(
        self,
        bytes: &mut std::vec::IntoIter<crate::directories::OwnedBytes>,
    ) -> PreparedStoreReads {
        PreparedStoreReads {
            resolved: self.resolved,
            blocks: self
                .blocks
                .into_iter()
                .map(|(doc, _)| {
                    (
                        doc,
                        bytes
                            .next()
                            .expect("validated read batch preserves range count"),
                    )
                })
                .collect(),
        }
    }
}

impl AsyncStoreReader {
    /// Open a document store from FileHandle
    /// Only loads footer and index into memory, data blocks are fetched on-demand
    #[cfg(any(feature = "native", feature = "wasm"))]
    pub(crate) async fn open(
        file_handle: FileHandle,
        directory_namespace: usize,
        segment_namespace: u128,
        cache: Arc<SharedStoreCache>,
    ) -> io::Result<Self> {
        Self::open_with_directory(
            file_handle,
            directory_namespace,
            segment_namespace,
            cache,
            None,
        )
        .await
    }

    pub(crate) async fn open_with_directory(
        file_handle: FileHandle,
        directory_namespace: usize,
        segment_namespace: u128,
        cache: Arc<SharedStoreCache>,
        compact: Option<FileHandle>,
    ) -> io::Result<Self> {
        let file_len = file_handle.len();
        // Footer: data_end(8) + dict_offset(8) + num_docs(4) + has_dict(4) + version(4) + magic(4) = 32 bytes
        if file_len < 32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Store too small",
            ));
        }

        // Read footer (32 bytes)
        let footer = file_handle
            .read_bytes_range(file_len - 32..file_len)
            .await?;
        let mut reader = footer.as_slice();
        let data_end_offset = reader.read_u64::<LittleEndian>()?;
        let dict_offset = reader.read_u64::<LittleEndian>()?;
        let num_docs = reader.read_u32::<LittleEndian>()?;
        let has_dict = reader.read_u32::<LittleEndian>()? != 0;
        let version = reader.read_u32::<LittleEndian>()?;
        let magic = reader.read_u32::<LittleEndian>()?;

        if magic != STORE_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid store magic",
            ));
        }
        if version != STORE_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported store version: {}", version),
            ));
        }

        let index_end = file_len - 32;
        if data_end_offset > index_end {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "store data section extends past its footer",
            ));
        }

        // Load dictionary if present, and compute index_start in one pass
        let (dict, index_start) = if has_dict {
            if dict_offset < data_end_offset || dict_offset >= index_end {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "store dictionary offset is out of bounds",
                ));
            }
            let dict_start = dict_offset;
            let dict_header_end = dict_start.checked_add(4).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "store dictionary range overflow",
                )
            })?;
            if dict_header_end > index_end {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "store dictionary length is truncated",
                ));
            }
            let dict_len_bytes = file_handle
                .read_bytes_range(dict_start..dict_header_end)
                .await?;
            let dict_len = (&dict_len_bytes[..]).read_u32::<LittleEndian>()? as u64;
            if dict_len > MAX_STORE_DICTIONARY_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "store dictionary exceeds safety limit",
                ));
            }
            let dict_end = dict_header_end.checked_add(dict_len).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "store dictionary range overflow",
                )
            })?;
            if dict_end > index_end {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "store dictionary is truncated",
                ));
            }
            let dict_bytes = file_handle
                .read_bytes_range(dict_header_end..dict_end)
                .await?;
            (
                Some(CompressionDict::from_owned_bytes(dict_bytes)),
                dict_end,
            )
        } else {
            if dict_offset != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "store without a dictionary has a dictionary offset",
                ));
            }
            (None, data_end_offset)
        };

        if index_start > index_end {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "store index offset is out of bounds",
            ));
        }

        let index = StoreIndex::open(
            file_handle.slice(index_start..index_end),
            compact,
            segment_namespace,
            num_docs,
            data_end_offset,
        )
        .await?;

        // Create lazy slice for data portion only
        let data_slice = file_handle.slice(0..data_end_offset);

        let cache_namespace = BlockCacheNamespace {
            directory: directory_namespace,
            segment: segment_namespace,
        };
        cache.register(cache_namespace);
        Ok(Self {
            data_slice,
            index,
            num_docs,
            dict,
            cache,
            cache_namespace,
        })
    }

    /// Export this segment's validated block directory as an optional .sdir file.
    pub fn write_compact_directory(&self, out: impl Write) -> io::Result<()> {
        self.index
            .resident()?
            .write(self.cache_namespace.segment, false, out)
    }

    /// Export SD02 for stores with more than 512 blocks. Smaller stores keep SD01.
    pub fn write_paged_directory(&self, out: impl Write) -> io::Result<()> {
        self.index
            .resident()?
            .write(self.cache_namespace.segment, true, out)
    }

    /// Number of documents
    pub fn num_docs(&self) -> u32 {
        self.num_docs
    }

    /// Number of blocks currently in the cache
    pub fn cached_blocks(&self) -> usize {
        self.cache.namespace_blocks(self.cache_namespace)
    }

    /// Heap bytes retained by decompressed blocks and their document offsets.
    pub fn cached_bytes(&self) -> usize {
        self.cache.namespace_bytes(self.cache_namespace)
    }

    /// Get a document by doc_id (async - may load block).
    pub async fn get(&self, doc_id: DocId, schema: &Schema) -> io::Result<Option<Document>> {
        self.get_with_reads(doc_id, schema, None, None, &PreparedStoreReads::default())
            .await
    }

    /// Get only the requested stored fields, skipping other serialized values.
    pub async fn get_fields(
        &self,
        doc_id: DocId,
        schema: &Schema,
        fields: &[u32],
    ) -> io::Result<Option<Document>> {
        self.get_with_reads(
            doc_id,
            schema,
            Some(fields),
            None,
            &PreparedStoreReads::default(),
        )
        .await
    }

    pub(crate) async fn get_with_reads(
        &self,
        doc_id: DocId,
        schema: &Schema,
        fields: Option<&[u32]>,
        window: Option<StoredValueWindow<'_>>,
        reads: &PreparedStoreReads,
    ) -> io::Result<Option<Document>> {
        if doc_id >= self.num_docs {
            return Ok(None);
        }
        let t = crate::observe::Timer::start();
        let entry = match reads.resolved.iter().find(|entry| {
            doc_id >= entry.first_doc_id && doc_id - entry.first_doc_id < entry.num_docs
        }) {
            Some(entry) => entry.clone(),
            None => self.find_block(doc_id).await?,
        };
        let compressed = reads
            .blocks
            .iter()
            .find(|(id, _)| *id == entry.first_doc_id)
            .map(|(_, bytes)| bytes.clone());
        let block = self.load_block(&entry, compressed).await?;
        let doc_bytes = block.doc_bytes(doc_id - entry.first_doc_id)?;
        let result = deserialize_document_inner(doc_bytes, schema, fields, window).map(Some);
        crate::observe::store_get(schema.index_label(), t.secs());
        result
    }

    /// Prepare unique lazy cache misses within the caller's remaining byte budget.
    /// Mapped views deliberately retain the allocation-free demand-read path.
    pub(crate) async fn plan_reads(
        &self,
        docs: &[DocId],
        remaining: &mut usize,
    ) -> io::Result<StoreReadPlan<'_>> {
        if docs.len() > FileHandle::MAX_BATCH_RANGES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "store read batch exceeds 32 documents",
            ));
        }
        if self.data_slice.is_sync() {
            return Ok(StoreReadPlan {
                data: &self.data_slice,
                resolved: Vec::new(),
                blocks: Vec::new(),
            });
        }
        let live = docs.iter().copied().filter(|&doc| doc < self.num_docs);
        let resolved = match &self.index {
            StoreIndex::Resident(index) => live
                .map(|doc| index.find(doc))
                .collect::<io::Result<Vec<_>>>()?,
            StoreIndex::Paged(index) => index.resolve(&live.collect::<Vec<_>>()).await?,
        };
        let mut entries = Vec::with_capacity(resolved.len());
        for entry in &resolved {
            if entries
                .iter()
                .any(|e: &StoreBlockIndex| e.first_doc_id == entry.first_doc_id)
            {
                continue;
            }
            let key = BlockCacheKey {
                namespace: self.cache_namespace,
                block: u64::from(entry.first_doc_id),
            };
            if self.cache.get(key).is_some() {
                continue;
            }
            let bytes = entry.length as usize;
            if bytes > *remaining {
                continue;
            } // Demand read, never drop a document.
            *remaining -= bytes;
            entries.push(entry.clone());
        }
        entries.sort_unstable_by_key(|entry| entry.offset);
        let blocks = entries
            .into_iter()
            .map(|entry| {
                entry
                    .offset
                    .checked_add(u64::from(entry.length))
                    .map(|end| (entry.first_doc_id, entry.offset..end))
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "store block range overflow")
                    })
            })
            .collect::<io::Result<Vec<_>>>()?;
        Ok(StoreReadPlan {
            resolved,
            data: &self.data_slice,
            blocks,
        })
    }

    /// Find the block index entry and load/cache the block for a given doc_id
    async fn find_block(&self, doc_id: DocId) -> io::Result<StoreBlockIndex> {
        match &self.index {
            StoreIndex::Resident(index) => index.find(doc_id),
            StoreIndex::Paged(index) => index.find(doc_id).await,
        }
    }

    async fn load_block(
        &self,
        entry: &StoreBlockIndex,
        prepared: Option<crate::directories::OwnedBytes>,
    ) -> io::Result<Arc<CachedBlock>> {
        let key = BlockCacheKey {
            namespace: self.cache_namespace,
            block: u64::from(entry.first_doc_id),
        };
        if let Some(block) = self.cache.get(key) {
            return Ok(block);
        }

        // Load from FileSlice
        let start = entry.offset;
        let end = start.checked_add(entry.length as u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "store block range overflow")
        })?;
        let compressed = match prepared {
            Some(bytes) => bytes,
            None => self.data_slice.read_bytes_range(start..end).await?,
        };

        // Use dictionary decompression if available
        let decompressed = if let Some(ref dict) = self.dict {
            crate::compression::decompress_with_dict_limited(
                compressed.as_slice(),
                dict,
                MAX_STORE_BLOCK_BYTES,
            )?
        } else {
            crate::compression::decompress_limited(compressed.as_slice(), MAX_STORE_BLOCK_BYTES)?
        };

        // Build offset table for O(1) doc lookup within the block
        let cached = CachedBlock::build(decompressed, entry.num_docs)?;
        Ok(self.cache.insert(key, Arc::new(cached)))
    }
}

/// Deserialize only specific fields from document bytes.
///
/// Skips over unwanted fields without allocating their values — just advances
/// the reader past their length-prefixed data. For large documents with many
/// fields (e.g., full text body), this avoids allocating/copying data that
/// the caller doesn't need.
pub fn deserialize_document_fields(
    data: &[u8],
    schema: &Schema,
    field_ids: &[u32],
) -> io::Result<Document> {
    deserialize_document_inner(data, schema, Some(field_ids), None)
}

/// Deserialize all fields from document bytes.
///
/// Delegates to the shared field-parsing core with no field filter.
pub fn deserialize_document(data: &[u8], schema: &Schema) -> io::Result<Document> {
    deserialize_document_inner(data, schema, None, None)
}

/// The values a caller will read from multi-valued stored fields.
///
/// A long document stores one value per chunk (thousands of spans), while a
/// search hit reads the few around its best passages. Values of `fields`
/// whose position is not in `ordinals` keep their position in the returned
/// document but are left as empty placeholders (empty text or bytes, JSON
/// null) instead of being validated, parsed and allocated. The caller must
/// read only the ordinals it asked for.
#[derive(Clone, Copy, Debug)]
pub struct StoredValueWindow<'a> {
    /// Stored field ids the window applies to.
    pub fields: &'a [u32],
    /// Value positions to decode, ascending.
    pub ordinals: &'a [u32],
}

/// Shared deserialization core. `field_filter = None` means all fields wanted.
fn deserialize_document_inner(
    data: &[u8],
    _schema: &Schema,
    field_filter: Option<&[u32]>,
    window: Option<StoredValueWindow<'_>>,
) -> io::Result<Document> {
    use crate::dsl::Field;

    let mut reader = data;
    let num_fields = reader.read_u32::<LittleEndian>()? as usize;
    let mut doc = Document::new();
    // Next value position of each windowed field seen so far.
    let mut positions: Vec<(u16, u32)> = Vec::new();

    for _ in 0..num_fields {
        let field_id = reader.read_u16::<LittleEndian>()?;
        let type_tag = reader.read_u8()?;

        let wanted = field_filter.is_none_or(|ids| ids.contains(&(field_id as u32)));
        let mut placeholder = false;
        if wanted
            && let Some(window) = window
            && window.fields.contains(&(field_id as u32))
        {
            let position = match positions.iter_mut().find(|(id, _)| *id == field_id) {
                Some((_, next)) => {
                    *next += 1;
                    *next - 1
                }
                None => {
                    positions.push((field_id, 1));
                    0
                }
            };
            placeholder = window.ordinals.binary_search(&position).is_err();
        }

        match type_tag {
            0 => {
                // Text
                let len = reader.read_u32::<LittleEndian>()? as usize;
                let bytes = take_document_bytes(&mut reader, len, "text field")?;
                if placeholder {
                    doc.add_text(Field(field_id as u32), "");
                } else if wanted {
                    let s = std::str::from_utf8(bytes)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    doc.add_text(Field(field_id as u32), s);
                }
            }
            1 => {
                // U64
                let v = reader.read_u64::<LittleEndian>()?;
                if wanted {
                    doc.add_u64(Field(field_id as u32), v);
                }
            }
            2 => {
                // I64
                let v = reader.read_i64::<LittleEndian>()?;
                if wanted {
                    doc.add_i64(Field(field_id as u32), v);
                }
            }
            3 => {
                // F64
                let v = reader.read_f64::<LittleEndian>()?;
                if wanted {
                    doc.add_f64(Field(field_id as u32), v);
                }
            }
            4 => {
                // Bytes
                let len = reader.read_u32::<LittleEndian>()? as usize;
                let bytes = take_document_bytes(&mut reader, len, "byte field")?;
                if placeholder {
                    doc.add_bytes(Field(field_id as u32), Vec::new());
                } else if wanted {
                    doc.add_bytes(Field(field_id as u32), bytes.to_vec());
                }
            }
            5 => {
                // SparseVector
                let count = reader.read_u32::<LittleEndian>()? as usize;
                let byte_len = count.checked_mul(8).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "sparse vector size overflow")
                })?;
                let bytes = take_document_bytes(&mut reader, byte_len, "sparse vector")?;
                if wanted {
                    let mut entries = Vec::new();
                    entries.try_reserve_exact(count).map_err(|_| {
                        io::Error::new(io::ErrorKind::InvalidData, "sparse vector is too large")
                    })?;
                    let mut vector_reader = bytes;
                    for _ in 0..count {
                        let idx = vector_reader.read_u32::<LittleEndian>()?;
                        let val = vector_reader.read_f32::<LittleEndian>()?;
                        entries.push((idx, val));
                    }
                    doc.add_sparse_vector(Field(field_id as u32), entries);
                }
            }
            6 => {
                // DenseVector
                let count = reader.read_u32::<LittleEndian>()? as usize;
                let byte_len = count.checked_mul(4).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "dense vector size overflow")
                })?;
                let bytes = take_document_bytes(&mut reader, byte_len, "dense vector")?;
                if wanted {
                    let mut values = vec![0.0f32; count];
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            bytes.as_ptr(),
                            values.as_mut_ptr() as *mut u8,
                            byte_len,
                        );
                    }
                    doc.add_dense_vector(Field(field_id as u32), values);
                }
            }
            7 => {
                // Json
                let len = reader.read_u32::<LittleEndian>()? as usize;
                let bytes = take_document_bytes(&mut reader, len, "JSON field")?;
                if placeholder {
                    doc.add_json(Field(field_id as u32), serde_json::Value::Null);
                } else if wanted {
                    let v: serde_json::Value = serde_json::from_slice(bytes)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    doc.add_json(Field(field_id as u32), v);
                }
            }
            8 => {
                // BinaryDenseVector
                let len = reader.read_u32::<LittleEndian>()? as usize;
                let bytes = take_document_bytes(&mut reader, len, "binary dense vector")?;
                if wanted {
                    doc.add_binary_dense_vector(Field(field_id as u32), bytes.to_vec());
                }
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Unknown field type tag: {}", type_tag),
                ));
            }
        }
    }

    Ok(doc)
}

fn take_document_bytes<'a>(reader: &mut &'a [u8], len: usize, field: &str) -> io::Result<&'a [u8]> {
    if len > reader.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("{field} is truncated"),
        ));
    }
    let (value, remaining) = reader.split_at(len);
    *reader = remaining;
    Ok(value)
}

/// Raw block info for store merging (without decompression)
#[derive(Debug, Clone)]
pub struct RawStoreBlock {
    pub first_doc_id: DocId,
    pub num_docs: u32,
    pub offset: u64,
    pub length: u32,
}

/// Store merger - concatenates compressed blocks from multiple stores without recompression
///
/// This is much faster than rebuilding stores since it avoids:
/// - Decompressing blocks from source stores
/// - Re-serializing documents
/// - Re-compressing blocks at level 22
///
/// Limitations:
/// - All source stores must NOT use dictionaries (or use the same dictionary)
/// - Doc IDs are remapped sequentially
pub struct StoreMerger<'a, W: Write> {
    writer: &'a mut W,
    index: Vec<StoreBlockIndex>,
    current_offset: u64,
    next_doc_id: DocId,
}

impl<'a, W: Write> StoreMerger<'a, W> {
    pub fn new(writer: &'a mut W) -> Self {
        Self {
            writer,
            index: Vec::new(),
            current_offset: 0,
            next_doc_id: 0,
        }
    }

    /// Append raw compressed blocks from a store file
    ///
    /// `data_slice` should be the data portion of the store (before index/footer)
    /// `blocks` contains the block metadata from the source store
    pub async fn append_store(
        &mut self,
        data_slice: &FileHandle,
        blocks: &[RawStoreBlock],
        cancellation: Option<&std::sync::atomic::AtomicBool>,
    ) -> io::Result<()> {
        for block in blocks {
            if cancellation
                .is_some_and(|cancelled| cancelled.load(std::sync::atomic::Ordering::Relaxed))
            {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "store merge cancelled",
                ));
            }
            // Read raw compressed block data
            let start = block.offset;
            let end = start.checked_add(block.length as u64).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "store block range overflow")
            })?;
            if end > data_slice.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "store block range is out of bounds",
                ));
            }
            let compressed_data = data_slice.read_bytes_range(start..end).await?;

            // Write to output
            self.writer.write_all(compressed_data.as_slice())?;

            // Add to index with remapped doc IDs
            self.index.push(StoreBlockIndex {
                first_doc_id: self.next_doc_id,
                offset: self.current_offset,
                length: block.length,
                num_docs: block.num_docs,
            });

            self.current_offset = self
                .current_offset
                .checked_add(block.length as u64)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "store size overflow"))?;
            self.next_doc_id = self
                .next_doc_id
                .checked_add(block.num_docs)
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "store document count overflow")
                })?;
        }

        Ok(())
    }

    /// Append blocks from a dict-compressed store by decompressing and recompressing.
    ///
    /// For stores that use dictionary compression, raw blocks can't be stacked
    /// directly because the decompressor needs the original dictionary.
    /// This method decompresses each block with the source dict, then
    /// recompresses without a dictionary so the merged output is self-contained.
    pub async fn append_store_recompressing(
        &mut self,
        store: &AsyncStoreReader,
        cancellation: Option<&std::sync::atomic::AtomicBool>,
    ) -> io::Result<()> {
        let dict = store.dict();
        let data_slice = store.data_slice();
        let blocks = store.index.resident()?.iter();

        for block in blocks {
            if cancellation
                .is_some_and(|cancelled| cancelled.load(std::sync::atomic::Ordering::Relaxed))
            {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "store merge cancelled",
                ));
            }
            let start = block.offset;
            let end = start.checked_add(block.length as u64).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "store block range overflow")
            })?;
            if end > data_slice.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "store block range is out of bounds",
                ));
            }
            let compressed = data_slice.read_bytes_range(start..end).await?;

            // Decompress with source dict (or without if no dict)
            let decompressed = if let Some(d) = dict {
                crate::compression::decompress_with_dict_limited(
                    compressed.as_slice(),
                    d,
                    MAX_STORE_BLOCK_BYTES,
                )?
            } else {
                crate::compression::decompress_limited(
                    compressed.as_slice(),
                    MAX_STORE_BLOCK_BYTES,
                )?
            };

            // Recompress without dictionary
            let recompressed = crate::compression::compress(
                &decompressed,
                crate::compression::CompressionLevel::default(),
            )?;

            self.writer.write_all(&recompressed)?;

            self.index.push(StoreBlockIndex {
                first_doc_id: self.next_doc_id,
                offset: self.current_offset,
                length: u32::try_from(recompressed.len()).map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "compressed store block too large",
                    )
                })?,
                num_docs: block.num_docs,
            });

            self.current_offset = self
                .current_offset
                .checked_add(recompressed.len() as u64)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "store size overflow"))?;
            self.next_doc_id = self
                .next_doc_id
                .checked_add(block.num_docs)
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "store document count overflow")
                })?;
        }

        Ok(())
    }

    /// Finish writing the merged store
    #[cfg(feature = "native")]
    pub(crate) async fn append_compacted(
        &mut self,
        store: &AsyncStoreReader,
        rows: &super::row_map::RowMap,
        cancellation: Option<&std::sync::atomic::AtomicBool>,
        memory_budget: usize,
    ) -> io::Result<()> {
        if store
            .index
            .resident()?
            .docs
            .len()
            .saturating_mul(std::mem::size_of::<StoreBlockIndex>())
            > memory_budget / 8
        {
            return Err(io::Error::other(
                "store compaction directory exceeds scratch budget",
            ));
        }
        for entry in store.index.resident()?.iter() {
            if cancellation.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Acquire)) {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "store compaction cancelled",
                ));
            }
            let end = entry
                .first_doc_id
                .checked_add(entry.num_docs)
                .filter(|&end| end <= rows.physical())
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "store block exceeds compaction map",
                    )
                })?;
            let count = rows.count(entry.first_doc_id..end);
            if count == 0 {
                continue;
            }
            if count == entry.num_docs && !store.has_dict() {
                self.append_store(
                    store.data_slice(),
                    &[RawStoreBlock {
                        first_doc_id: entry.first_doc_id,
                        num_docs: entry.num_docs,
                        offset: entry.offset,
                        length: entry.length,
                    }],
                    cancellation,
                )
                .await?;
                continue;
            }
            if entry.length as usize > memory_budget / 4 {
                return Err(io::Error::other(
                    "store block exceeds compaction scratch budget",
                ));
            }
            let compressed = store
                .data_slice
                .read_bytes_range(entry.offset..entry.offset + u64::from(entry.length))
                .await?;
            let data = match store.dict() {
                Some(dict) => crate::compression::decompress_with_dict_limited(
                    compressed.as_slice(),
                    dict,
                    memory_budget / 4,
                )?,
                None => crate::compression::decompress_limited(
                    compressed.as_slice(),
                    memory_budget / 4,
                )?,
            };
            let block = CachedBlock::build(data, entry.num_docs)?;
            let mut retained = Vec::new();
            for local in 0..entry.num_docs {
                if rows.get(entry.first_doc_id + local).is_some() {
                    let bytes = block.doc_bytes(local)?;
                    retained.write_u32::<LittleEndian>(bytes.len() as u32)?;
                    retained.extend_from_slice(bytes);
                }
            }
            let compressed = crate::compression::compress(&retained, CompressionLevel::default())?;
            self.writer.write_all(&compressed)?;
            self.index.push(StoreBlockIndex {
                first_doc_id: self.next_doc_id,
                num_docs: count,
                offset: self.current_offset,
                length: u32::try_from(compressed.len())
                    .map_err(|_| io::Error::other("compacted store block too large"))?,
            });
            self.current_offset += compressed.len() as u64;
            self.next_doc_id += count;
        }
        Ok(())
    }

    /// Finish writing the merged store
    pub fn finish(self) -> io::Result<u32> {
        let data_end_offset = self.current_offset;

        // No dictionary support for merged stores (would need same dict across all sources)
        let dict_offset = 0u64;

        // Write index + footer
        write_store_index_and_footer(
            self.writer,
            &self.index,
            data_end_offset,
            dict_offset,
            self.next_doc_id,
            false,
        )?;

        Ok(self.next_doc_id)
    }
}

impl AsyncStoreReader {
    /// Get raw block metadata for merging without reading payloads.
    /// Returns `Unsupported` for a paged remote directory. Reopen the
    /// ordinary store without compact metadata for maintenance.
    pub fn raw_blocks(&self) -> io::Result<Vec<RawStoreBlock>> {
        Ok(self
            .index
            .resident()?
            .iter()
            .map(|entry| RawStoreBlock {
                first_doc_id: entry.first_doc_id,
                num_docs: entry.num_docs,
                offset: entry.offset,
                length: entry.length,
            })
            .collect())
    }

    /// Get the data slice for raw block access
    pub fn data_slice(&self) -> &FileHandle {
        &self.data_slice
    }

    /// Check if this store uses a dictionary (incompatible with raw merging)
    pub fn has_dict(&self) -> bool {
        self.dict.is_some()
    }

    /// Get the decompression dictionary (if any)
    pub fn dict(&self) -> Option<&CompressionDict> {
        self.dict.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A value window keeps every value's position, decodes the requested
    /// positions of its fields exactly, and leaves the rest of those fields
    /// as placeholders. Fields outside the window are untouched.
    #[test]
    fn stored_value_window_decodes_only_requested_positions() {
        use crate::dsl::{Field, FieldValue};
        let mut builder = Schema::builder();
        let title = builder.add_text_field("title", false, true);
        let span = builder.add_json_field("span", true);
        let note = builder.add_text_field("note", false, true);
        let schema = builder.build();
        let mut document = Document::new();
        document.add_text(title, "kept title");
        for chunk in 0..6u32 {
            // Interleave the fields: positions count per field, not per row.
            document.add_json(
                span,
                serde_json::json!({"start": chunk * 10, "end": chunk * 10 + 9}),
            );
            document.add_text(note, format!("note {chunk}"));
        }
        let bytes = serialize_document(&document, &schema).unwrap();

        let all = deserialize_document_inner(&bytes, &schema, None, None).unwrap();
        let windowed = deserialize_document_inner(
            &bytes,
            &schema,
            None,
            Some(StoredValueWindow {
                fields: &[span.0, note.0],
                ordinals: &[1, 4],
            }),
        )
        .unwrap();
        let values = |doc: &Document, field: Field| doc.get_all(field).cloned().collect::<Vec<_>>();
        assert_eq!(values(&windowed, title), values(&all, title));
        for field in [span, note] {
            let (full, kept) = (values(&all, field), values(&windowed, field));
            assert_eq!(kept.len(), full.len());
            for (position, (full, kept)) in full.iter().zip(&kept).enumerate() {
                if position == 1 || position == 4 {
                    assert_eq!(kept, full, "position {position}");
                } else {
                    assert!(
                        matches!(kept, FieldValue::Json(serde_json::Value::Null))
                            || matches!(kept, FieldValue::Text(text) if text.is_empty()),
                        "position {position}: {kept:?}"
                    );
                }
            }
        }
        // A field filter still applies, and the window only narrows it.
        let filtered = deserialize_document_inner(
            &bytes,
            &schema,
            Some(&[span.0]),
            Some(StoredValueWindow {
                fields: &[span.0],
                ordinals: &[5],
            }),
        )
        .unwrap();
        assert_eq!(values(&filtered, title).len(), 0);
        assert_eq!(values(&filtered, note).len(), 0);
        assert_eq!(values(&filtered, span)[5], values(&all, span)[5]);
        assert!(matches!(
            values(&filtered, span)[0],
            FieldValue::Json(serde_json::Value::Null)
        ));
    }

    #[cfg(feature = "native")]
    fn raw_store_bytes(
        num_threads: usize,
        compression_level: CompressionLevel,
        documents: &[Vec<u8>],
    ) -> Vec<u8> {
        let mut output = Vec::new();
        let mut store = EagerParallelStoreWriter::with_compression_level(
            &mut output,
            num_threads,
            compression_level,
        );
        for document in documents {
            store.store_raw(document).unwrap();
        }
        assert_eq!(store.finish().unwrap() as usize, documents.len());
        output
    }

    #[cfg(feature = "native")]
    #[tokio::test]
    async fn compact_directory_round_trip_and_corruption() {
        let docs = vec![vec![7; STORE_BLOCK_SIZE]; 5];
        let handle = |bytes| FileHandle::from_bytes(crate::directories::OwnedBytes::new(bytes));
        let data = handle(raw_store_bytes(1, CompressionLevel::FAST, &docs));
        let cache = Arc::new(SharedStoreCache::new(0));
        let original = AsyncStoreReader::open(data.clone(), 0, 42, cache.clone())
            .await
            .unwrap();
        let mut bytes = Vec::new();
        original.write_compact_directory(&mut bytes).unwrap();
        let reopen = |bytes| {
            AsyncStoreReader::open_with_directory(
                data.clone(),
                0,
                42,
                cache.clone(),
                Some(handle(bytes)),
            )
        };
        let compact = reopen(bytes.clone()).await.unwrap();
        assert_eq!(
            compact.index.resident().unwrap().docs,
            original.index.resident().unwrap().docs
        );
        assert_eq!(
            compact.index.resident().unwrap().offsets,
            original.index.resident().unwrap().offsets
        );
        for offset in [0, 4, 20, 24, bytes.len() - 1] {
            let mut damaged = bytes.clone();
            damaged[offset] ^= 1;
            assert!(reopen(damaged).await.is_err());
        }
        bytes.pop();
        assert!(reopen(bytes).await.is_err());
    }

    #[cfg(feature = "native")]
    #[tokio::test]
    async fn paged_directory_reads_only_selected_leaves_and_rejects_corruption() {
        use crate::directories::OwnedBytes;
        let docs = vec![vec![7; STORE_BLOCK_SIZE]; 1027];
        let data = FileHandle::from_bytes(OwnedBytes::new(raw_store_bytes(
            1,
            CompressionLevel::FAST,
            &docs,
        )));
        let cache = Arc::new(SharedStoreCache::new(0));
        let original = AsyncStoreReader::open(data.clone(), 0, 42, cache.clone())
            .await
            .unwrap();
        let mut raw = Vec::new();
        original.write_paged_directory(&mut raw).unwrap();
        let data = FileHandle::lazy(
            data.len(),
            Arc::new(move |range| {
                let bytes = data.read_bytes_range_sync(range);
                Box::pin(async move { bytes })
            }),
        );
        let ranges = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let reopen = |bytes: Vec<u8>| {
            let ranges = ranges.clone();
            let handle = FileHandle::from_bytes(OwnedBytes::new(bytes));
            let lazy = FileHandle::lazy(
                handle.len(),
                Arc::new(move |range| {
                    ranges.lock().push(range.clone());
                    let bytes = handle.read_bytes_range_sync(range);
                    Box::pin(async move { bytes })
                }),
            );
            AsyncStoreReader::open_with_directory(data.clone(), 0, 42, cache.clone(), Some(lazy))
        };
        let paged = reopen(raw.clone()).await.unwrap();
        assert_eq!(ranges.lock().as_slice(), std::slice::from_ref(&(0..136)));
        ranges.lock().clear();
        let mut remaining = FileHandle::MAX_BATCH_BYTES;
        let plan = paged
            .plan_reads(&[1026, 0, 1, 0, 1027], &mut remaining)
            .await
            .unwrap();
        assert_eq!(plan.requests().count(), 3);
        assert_eq!(ranges.lock().len(), 2);
        let mut legacy = Vec::new();
        original.write_compact_directory(&mut legacy).unwrap();
        let resident = reopen(legacy).await.unwrap();
        assert_eq!(resident.raw_blocks().unwrap().len(), 1027);
        assert!(paged.raw_blocks().is_err());
        for doc in [0, 511, 512, 1023, 1024, 1026] {
            let expected = original.find_block(doc).await.unwrap();
            let entry = paged.find_block(doc).await.unwrap();
            assert_eq!(
                (
                    entry.first_doc_id,
                    entry.num_docs,
                    entry.offset,
                    entry.length
                ),
                (
                    expected.first_doc_id,
                    expected.num_docs,
                    expected.offset,
                    expected.length
                )
            );
        }
        for offset in [0, 4, 20, 24, 40, 135] {
            let mut bad = raw.clone();
            bad[offset] ^= 1;
            assert!(reopen(bad).await.is_err());
        }
        let mut bad = raw.clone();
        *bad.last_mut().unwrap() ^= 1;
        let damaged = reopen(bad).await.unwrap();
        damaged.find_block(0).await.unwrap();
        assert!(damaged.find_block(1026).await.is_err());
        // Even with valid checksums the leaf must account for the
        // exact number of documents and bytes advertised by its row.
        use sha2::{Digest, Sha256};
        let mut bad = raw.clone();
        *bad.last_mut().unwrap() = 2;
        let start = 136 + u32::from_le_bytes(bad[84..88].try_into().unwrap()) as usize;
        let hash = Sha256::digest(&bad[start..]);
        bad[120..136].copy_from_slice(&hash[..16]);
        let hash = Sha256::digest(&bad[40..136]);
        bad[24..40].copy_from_slice(&hash[..16]);
        assert!(reopen(bad).await.unwrap().find_block(1026).await.is_err());
        raw.pop();
        assert!(reopen(raw).await.is_err());
    }

    #[cfg(feature = "native")]
    async fn prepare_store_reads(
        reader: &AsyncStoreReader,
        ids: &[DocId],
        remaining: &mut usize,
    ) -> io::Result<PreparedStoreReads> {
        let plan = reader.plan_reads(ids, remaining).await?;
        let requests: Vec<_> = plan.requests().collect();
        let mut bytes = FileHandle::read_many(&requests).await?.into_iter();
        Ok(plan.complete(&mut bytes))
    }

    #[cfg(feature = "native")]
    #[tokio::test]
    async fn prepared_store_reads_deduplicate_overlap_and_preserve_projected_documents() {
        use crate::directories::OwnedBytes;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let mut builder = crate::SchemaBuilder::default();
        let body = builder.add_bytes_field("body", true);
        let title = builder.add_text_field("title", false, true);
        let schema = builder.build();
        let docs: Vec<_> = (0..16)
            .map(|i| {
                let mut doc = Document::new();
                doc.add_bytes(
                    body,
                    (0..80_000)
                        .map(|n| ((n * 31 + n / 17 + i) % 251) as u8)
                        .collect(),
                );
                doc.add_text(title, format!("document {i}"));
                doc
            })
            .collect();
        let raw: Vec<_> = docs
            .iter()
            .map(|doc| serialize_document(doc, &schema).unwrap())
            .collect();
        let data = Arc::new(raw_store_bytes(1, CompressionLevel::FAST, &raw));
        for cache_bytes in [0, 32 * 1024 * 1024] {
            let calls = Arc::new(AtomicUsize::new(0));
            let active = Arc::new(AtomicUsize::new(0));
            let peak = Arc::new(AtomicUsize::new(0));
            let (bytes, observed, running, maximum) =
                (data.clone(), calls.clone(), active.clone(), peak.clone());
            let handle = FileHandle::lazy(
                bytes.len() as u64,
                Arc::new(move |range| {
                    let (bytes, observed, running, maximum) = (
                        bytes.clone(),
                        observed.clone(),
                        running.clone(),
                        maximum.clone(),
                    );
                    Box::pin(async move {
                        observed.fetch_add(1, Ordering::SeqCst);
                        let n = running.fetch_add(1, Ordering::SeqCst) + 1;
                        maximum.fetch_max(n, Ordering::SeqCst);
                        tokio::task::yield_now().await;
                        running.fetch_sub(1, Ordering::SeqCst);
                        Ok(OwnedBytes::from_arc_vec(
                            bytes,
                            range.start as usize..range.end as usize,
                        ))
                    })
                }),
            );
            let reader =
                AsyncStoreReader::open(handle, 0, 0, Arc::new(SharedStoreCache::new(cache_bytes)))
                    .await
                    .unwrap();
            calls.store(0, Ordering::SeqCst);
            let ids = [15, 1, 0, 15, 9, 8, 7, 6, 5, 4, 3, 2, 16];
            let mut remaining = 8 * 1024 * 1024;
            let reads = prepare_store_reads(&reader, &ids, &mut remaining)
                .await
                .unwrap();
            assert_eq!(calls.load(Ordering::SeqCst), reads.blocks.len());
            assert!(reads.blocks.len() > 1);
            assert!(peak.load(Ordering::SeqCst) > 1 && peak.load(Ordering::SeqCst) <= 8);
            assert_eq!(
                8 * 1024 * 1024 - remaining,
                reads.blocks.iter().map(|(_, b)| b.len()).sum::<usize>()
            );
            let prepared_calls = calls.load(Ordering::SeqCst);
            for &id in &ids {
                let actual = reader
                    .get_with_reads(id, &schema, Some(&[title.0]), None, &reads)
                    .await
                    .unwrap();
                if id == 16 {
                    assert!(actual.is_none());
                    continue;
                }
                let actual = actual.unwrap();
                assert_eq!(
                    actual.get_all(title).collect::<Vec<_>>(),
                    docs[id as usize].get_all(title).collect::<Vec<_>>()
                );
                assert!(actual.get_all(body).next().is_none());
            }
            assert_eq!(
                calls.load(Ordering::SeqCst),
                prepared_calls,
                "hydration reuses prepared compressed bytes even with cache disabled"
            );
            let none = prepare_store_reads(&reader, &ids, &mut 0).await.unwrap();
            assert!(none.blocks.is_empty());
            let actual = reader
                .get_with_reads(15, &schema, None, None, &none)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(serialize_document(&actual, &schema).unwrap(), raw[15]);
            if cache_bytes != 0 {
                let cached = prepare_store_reads(&reader, &ids, &mut (8 * 1024 * 1024))
                    .await
                    .unwrap();
                assert!(cached.blocks.is_empty());
            }
        }
    }

    #[cfg(feature = "native")]
    #[test]
    fn parallel_store_is_byte_identical_across_worker_counts() {
        // Variable-sized, non-uniform blocks make completion order differ
        // readily without changing block boundaries or encoded bytes.
        let documents: Vec<Vec<u8>> = (0..64usize)
            .map(|doc| {
                let len = 1_000 + (doc * 7_919 % 40_000);
                (0..len)
                    .map(|offset| ((doc * 17 + offset * 31 + offset / 7) % 251) as u8)
                    .collect()
            })
            .collect();

        let single_worker = raw_store_bytes(1, CompressionLevel::FAST, &documents);
        let four_workers = raw_store_bytes(4, CompressionLevel::FAST, &documents);
        assert_eq!(four_workers, single_worker);
    }

    #[cfg(feature = "native")]
    #[test]
    fn parallel_stores_share_same_width_compression_executor() {
        let first_documents: Vec<Vec<u8>> = (0..12)
            .map(|doc| vec![(doc * 17 + 3) as u8; STORE_BLOCK_SIZE + doc * 97])
            .collect();
        let second_documents: Vec<Vec<u8>> = (0..12)
            .map(|doc| vec![(doc * 29 + 7) as u8; STORE_BLOCK_SIZE + doc * 131])
            .collect();
        let expected_first = raw_store_bytes(1, CompressionLevel::FAST, &first_documents);
        let expected_second = raw_store_bytes(1, CompressionLevel::BETTER, &second_documents);

        let mut first_output = Vec::new();
        let mut second_output = Vec::new();
        let mut first = EagerParallelStoreWriter::with_compression_level(
            &mut first_output,
            3,
            CompressionLevel::FAST,
        );
        let mut second = EagerParallelStoreWriter::with_compression_level(
            &mut second_output,
            3,
            CompressionLevel::BETTER,
        );

        assert!(Arc::ptr_eq(
            &first.workers.executor,
            &second.workers.executor
        ));
        assert_eq!(first.workers.num_threads(), 3);
        assert_eq!(second.workers.num_threads(), 3);

        for (first_document, second_document) in first_documents.iter().zip(&second_documents) {
            first.store_raw(first_document).unwrap();
            second.store_raw(second_document).unwrap();
        }
        assert_eq!(first.finish().unwrap(), first_documents.len() as u32);
        assert_eq!(second.finish().unwrap(), second_documents.len() as u32);
        assert_eq!(first_output, expected_first);
        assert_eq!(second_output, expected_second);
    }

    #[cfg(feature = "native")]
    #[test]
    fn parallel_store_bounds_in_flight_blocks_and_streams_before_finish() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingWriter(Arc<AtomicUsize>);
        impl Write for CountingWriter {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.0.fetch_add(bytes.len(), Ordering::Relaxed);
                Ok(bytes.len())
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let bytes_written = Arc::new(AtomicUsize::new(0));
        let mut output = CountingWriter(Arc::clone(&bytes_written));
        let mut store = EagerParallelStoreWriter::new(&mut output, 3);
        assert_eq!(store.workers.num_threads(), 3);
        assert_eq!(store.max_in_flight, 6);

        let document = vec![7u8; STORE_BLOCK_SIZE];
        for _ in 0..24 {
            store.store_raw(&document).unwrap();
            assert!(store.outstanding_blocks() < store.max_in_flight);
            assert_eq!(
                store.outstanding_blocks(),
                store.pending_results + store.ready_blocks.len()
            );
        }

        // Hitting the in-flight bound drains sequence-ready results directly
        // to the destination instead of retaining the complete store.
        assert!(bytes_written.load(Ordering::Relaxed) > 0);
        assert_eq!(store.finish().unwrap(), 24);
    }

    #[cfg(feature = "native")]
    #[test]
    fn parallel_store_zero_threads_falls_back_to_one_worker() {
        let mut output = Vec::new();
        let store = EagerParallelStoreWriter::new(&mut output, 0);
        assert_eq!(store.workers.num_threads(), 1);
        assert_eq!(store.max_in_flight, 2);
        assert_eq!(store.finish().unwrap(), 0);
        // Empty block index (u32 count) plus the 32-byte footer.
        assert_eq!(output.len(), 36);
    }

    #[test]
    fn cached_block_rejects_truncated_and_trailing_documents() {
        assert!(CachedBlock::build(vec![8, 0, 0, 0, 1], 1).is_err());
        assert!(CachedBlock::build(vec![0, 0, 0, 0, 1], 1).is_err());
    }

    #[test]
    fn document_store_block_limit_is_256_mib() {
        assert_eq!(MAX_STORE_BLOCK_BYTES, 256 * 1024 * 1024);
    }

    #[test]
    fn document_deserializer_rejects_length_prefixed_slice_overrun() {
        let schema = Schema::builder().build();
        let truncated_text = [1, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, b'x'];
        assert!(deserialize_document(&truncated_text, &schema).is_err());

        let truncated_sparse = [1, 0, 0, 0, 0, 0, 5, 2, 0, 0, 0, 1, 0, 0, 0];
        assert!(deserialize_document(&truncated_sparse, &schema).is_err());
    }
}
