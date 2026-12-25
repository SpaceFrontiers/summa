//! Dense vector streaming build (footer-based format).
//!
//! Streams each field's flat data directly to disk, then writes TOC + footer.
//! ANN payloads are built and written one field at a time so large fields do
//! not retain every packed index alongside every raw builder.

use std::io::Write;

use rustc_hash::FxHashMap;

use crate::Result;
#[cfg(feature = "native")]
use crate::dsl::VectorIndexType;
use crate::dsl::{DenseVectorQuantization, Field, FieldType, Schema};
use crate::segment::format::{DenseVectorTocEntry, write_dense_toc_and_footer};
use crate::segment::vector_data::FlatVectorData;

use crate::DocId;

/// Builder for dense vector index
///
/// Collects vectors with ordinal tracking for multi-valued fields.
pub(super) struct DenseVectorBuilder {
    /// Dimension of vectors
    pub dim: usize,
    /// Document IDs with ordinals: (doc_id, ordinal)
    pub doc_ids: Vec<(DocId, u16)>,
    /// Flat vector storage (doc_ids.len() * dim floats)
    pub vectors: Vec<f32>,
}

impl DenseVectorBuilder {
    pub fn new(dim: usize) -> Self {
        // Pre-allocate for ~16 vectors to avoid early reallocation chains
        Self {
            dim,
            doc_ids: Vec::with_capacity(16),
            vectors: Vec::with_capacity(16 * dim),
        }
    }

    pub fn add(&mut self, doc_id: DocId, ordinal: u16, vector: &[f32]) {
        debug_assert_eq!(vector.len(), self.dim, "Vector dimension mismatch");
        self.doc_ids.push((doc_id, ordinal));
        self.vectors.extend_from_slice(vector);
    }

    pub fn len(&self) -> usize {
        self.doc_ids.len()
    }
}

/// Builder for binary dense vector index
///
/// Collects packed-bit vectors with ordinal tracking for multi-valued fields.
pub(super) struct BinaryDenseVectorBuilder {
    /// Number of bits (dimensions)
    pub dim_bits: usize,
    /// Bytes per vector: ceil(dim_bits/8)
    pub byte_len: usize,
    /// Document IDs with ordinals: (doc_id, ordinal)
    pub doc_ids: Vec<(DocId, u16)>,
    /// Flat packed-bit storage (doc_ids.len() * byte_len bytes)
    pub vectors: Vec<u8>,
}

impl BinaryDenseVectorBuilder {
    pub fn new(dim_bits: usize) -> Self {
        let byte_len = dim_bits.div_ceil(8);
        Self {
            dim_bits,
            byte_len,
            doc_ids: Vec::with_capacity(16),
            vectors: Vec::with_capacity(16 * byte_len),
        }
    }

    pub fn add(&mut self, doc_id: DocId, ordinal: u16, packed_bytes: &[u8]) {
        debug_assert_eq!(
            packed_bytes.len(),
            self.byte_len,
            "Binary vector byte length mismatch: expected {}, got {}",
            self.byte_len,
            packed_bytes.len()
        );
        self.doc_ids.push((doc_id, ordinal));
        self.vectors.extend_from_slice(packed_bytes);
    }

    pub fn len(&self) -> usize {
        self.doc_ids.len()
    }
}

#[cfg(feature = "native")]
fn build_dense_ann_blob(
    field_id: u32,
    builder: &DenseVectorBuilder,
    schema: &Schema,
    trained: Option<&super::super::TrainedVectorStructures>,
) -> Result<Option<(u8, Vec<u8>)>> {
    let Some(config) = schema
        .get_field_entry(Field(field_id))
        .and_then(|entry| entry.dense_vector_config.as_ref())
    else {
        return Ok(None);
    };

    let dim = builder.dim;
    let blob = match config.index_type {
        VectorIndexType::Tq => {
            super::super::ann_build::build_tq_flat(dim, &builder.doc_ids, &builder.vectors)
                .map(|bytes| (super::super::ann_build::TQ_FLAT_TYPE, bytes))
        }
        VectorIndexType::IvfTq => {
            // Only the coarse router is trained; segments stay flat until a
            // compatible generation exists.
            let Some(centroids) = trained.and_then(|trained| trained.centroids.get(&field_id))
            else {
                return Ok(None);
            };
            super::super::ann_build::build_ivf_tq(
                dim,
                config.ivf_routing,
                centroids,
                &builder.doc_ids,
                &builder.vectors,
            )
            .map(|bytes| (super::super::ann_build::IVF_TQ_TYPE, bytes))
        }
        VectorIndexType::Scann => {
            if config.soar.is_some() {
                return Err(crate::Error::Schema(format!(
                    "ScaNN field {field_id} enables SOAR, but ScaNN SOAR secondary assignments are not implemented; set soar: null before building"
                )));
            }
            let Some(artifact) = trained.and_then(|trained| trained.scann_artifacts.get(&field_id))
            else {
                // Geometry-derived deferred training intentionally keeps new
                // segments flat until the first global generation is ready.
                return Ok(None);
            };
            super::super::ann_build::build_scann_ah(artifact, &builder.doc_ids, &builder.vectors)
                .map(|bytes| (super::super::ann_build::SCANN_AH_TYPE, bytes))
        }
        _ => return Ok(None),
    };
    let (index_type, bytes) = blob?;
    log::info!(
        "[dense_vector_build] index={} built ANN(type={}) for field {} ({} vectors, {})",
        schema.index_label(),
        index_type,
        field_id,
        builder.doc_ids.len(),
        crate::format_bytes(bytes.len() as u64)
    );
    Ok(Some((index_type, bytes)))
}

/// Stream dense and binary dense vectors directly to disk (zero-buffer for vector data).
///
/// Computes sizes deterministically (no trial serialization needed), writes
/// a small header, then streams each field's raw data directly to the writer.
/// Both dense (f32/f16/u8) and binary dense (packed bits) vectors share a single
/// TOC + footer to avoid the double-footer bug.
pub(super) fn build_vectors_streaming(
    dense_vectors: FxHashMap<u32, DenseVectorBuilder>,
    binary_vectors: FxHashMap<u32, BinaryDenseVectorBuilder>,
    schema: &Schema,
    trained: Option<&super::super::TrainedVectorStructures>,
    writer: &mut dyn Write,
) -> Result<()> {
    let mut fields: Vec<(u32, DenseVectorBuilder)> = dense_vectors
        .into_iter()
        .filter(|(_, b)| b.len() > 0)
        .collect();
    fields.sort_by_key(|(id, _)| *id);

    let mut binary_fields: Vec<(u32, BinaryDenseVectorBuilder)> = binary_vectors
        .into_iter()
        .filter(|(_, b)| b.len() > 0)
        .collect();
    binary_fields.sort_by_key(|(id, _)| *id);

    if fields.is_empty() && binary_fields.is_empty() {
        return Ok(());
    }

    // Resolve quantization config per field from schema
    let quants: Vec<DenseVectorQuantization> = fields
        .iter()
        .map(|(field_id, builder)| {
            let entry = schema.get_field_entry(Field(*field_id)).ok_or_else(|| {
                crate::Error::Schema(format!(
                    "dense vector builder references unknown field {field_id}"
                ))
            })?;
            let config = entry
                .dense_vector_config
                .as_ref()
                .filter(|_| entry.field_type == FieldType::DenseVector)
                .ok_or_else(|| {
                    crate::Error::Schema(format!(
                        "dense vector builder field {field_id} does not match its schema type"
                    ))
                })?;
            if builder.dim != config.dim {
                return Err(crate::Error::Schema(format!(
                    "dense vector builder field {field_id} has dimension {}, schema expects {}",
                    builder.dim, config.dim
                )));
            }
            Ok(config.quantization)
        })
        .collect::<Result<_>>()?;

    for (field_id, builder) in &binary_fields {
        let entry = schema.get_field_entry(Field(*field_id)).ok_or_else(|| {
            crate::Error::Schema(format!(
                "binary vector builder references unknown field {field_id}"
            ))
        })?;
        let config = entry
            .binary_dense_vector_config
            .as_ref()
            .filter(|_| entry.field_type == FieldType::BinaryDenseVector)
            .ok_or_else(|| {
                crate::Error::Schema(format!(
                    "binary vector builder field {field_id} does not match its schema type"
                ))
            })?;
        if builder.dim_bits != config.dim {
            return Err(crate::Error::Schema(format!(
                "binary vector builder field {field_id} has dimension {}, schema expects {}",
                builder.dim_bits, config.dim
            )));
        }
    }

    // Compute sizes using deterministic formula (no serialization needed)
    let mut field_sizes: Vec<usize> = Vec::with_capacity(fields.len());
    for (i, (_field_id, builder)) in fields.iter().enumerate() {
        field_sizes.push(FlatVectorData::validate_dense_input(
            builder.dim,
            &builder.vectors,
            &builder.doc_ids,
            quants[i],
        )?);
    }
    let binary_field_sizes: Vec<usize> = binary_fields
        .iter()
        .map(|(_, builder)| {
            FlatVectorData::validate_binary_input(
                builder.dim_bits,
                &builder.vectors,
                &builder.doc_ids,
            )
        })
        .collect::<std::io::Result<_>>()?;

    // Data-first format: stream field data, then write TOC + footer at end.
    // Data starts at file offset 0 → mmap page-aligned, no alignment copies.
    let toc_capacity = fields
        .len()
        .checked_add(binary_fields.len())
        .and_then(|field_count| field_count.checked_mul(2))
        .ok_or_else(|| {
            crate::Error::Internal("dense-vector TOC capacity overflows usize".into())
        })?;
    let mut toc: Vec<DenseVectorTocEntry> = Vec::with_capacity(toc_capacity);
    let mut current_offset = 0u64;

    #[cfg(not(feature = "native"))]
    let _ = trained;

    // Stream each field's flat data, then build and immediately write its ANN
    // payload. At most one final ANN blob is retained at a time.
    for (i, (field_id, builder)) in fields.into_iter().enumerate() {
        let data_offset = current_offset;
        let maxsim = schema
            .get_field_entry(Field(field_id))
            .and_then(|entry| entry.dense_vector_config.as_ref())
            .map(|config| config.index_type);
        let (stored_type, field_size) = if let Some(VectorIndexType::Maxsim { bits }) = maxsim {
            let size = crate::segment::maxsim_codes::write_encoded(
                crate::segment::maxsim_codes::Codec::new(builder.dim, bits)?,
                &builder.vectors,
                &builder.doc_ids,
                writer,
            )?;
            (super::super::ann_build::MAXSIM_CODES_TYPE, size)
        } else {
            FlatVectorData::serialize_binary_from_flat_streaming(
                builder.dim,
                &builder.vectors,
                &builder.doc_ids,
                quants[i],
                writer,
            )
            .map_err(crate::Error::Io)?;
            let size = u64::try_from(field_sizes[i])
                .map_err(|_| crate::Error::Internal("flat vector size exceeds u64".into()))?;
            (super::super::ann_build::FLAT_TYPE, size)
        };
        current_offset = current_offset
            .checked_add(field_size)
            .ok_or_else(|| crate::Error::Internal("vector output offset exceeds u64".into()))?;
        toc.push(DenseVectorTocEntry {
            field_id,
            index_type: stored_type,
            offset: data_offset,
            size: field_size,
        });
        // Pad to 8-byte boundary so next field's mmap slice is aligned
        let pad = (8 - (current_offset % 8)) % 8;
        if pad > 0 {
            writer.write_all(&[0u8; 8][..pad as usize])?;
            current_offset = current_offset.checked_add(pad).ok_or_else(|| {
                crate::Error::Internal("vector output padding exceeds u64".into())
            })?;
        }

        #[cfg(feature = "native")]
        if let Some((index_type, blob)) = build_dense_ann_blob(field_id, &builder, schema, trained)?
        {
            let data_offset = current_offset;
            let blob_len = u64::try_from(blob.len())
                .map_err(|_| crate::Error::Internal("ANN blob size exceeds u64".into()))?;
            writer.write_all(&blob)?;
            current_offset = current_offset
                .checked_add(blob_len)
                .ok_or_else(|| crate::Error::Internal("vector output offset exceeds u64".into()))?;
            toc.push(DenseVectorTocEntry {
                field_id,
                index_type,
                offset: data_offset,
                size: blob_len,
            });
            let pad = (8 - (current_offset % 8)) % 8;
            if pad > 0 {
                writer.write_all(&[0u8; 8][..pad as usize])?;
                current_offset = current_offset.checked_add(pad).ok_or_else(|| {
                    crate::Error::Internal("vector output padding exceeds u64".into())
                })?;
            }
        }
        // Builder and its ANN blob are both dropped before the next field.
    }

    // Stream binary dense vector fields (packed bits, Hamming distance)
    for ((field_id, builder), data_size) in binary_fields.into_iter().zip(binary_field_sizes) {
        #[cfg(feature = "native")]
        let num_vectors = builder.len();
        #[cfg(feature = "native")]
        let exact_size;
        #[cfg(not(feature = "native"))]
        let exact_size: Option<u64> = None;

        // Binary IVF payload (native only): assignment uses the same global
        // quantizer generation as every other segment.
        #[cfg(feature = "native")]
        {
            let mut locations = crate::segment::vector_locations::ExactLocations::default();
            let mut ann_len = None;
            let binary_config = schema
                .get_field_entry(Field(field_id))
                .and_then(|e| e.binary_dense_vector_config.as_ref());
            let quantizer = trained.and_then(|trained| trained.binary_quantizers.get(&field_id));
            if let (Some(cfg), Some(quantizer)) = (binary_config, quantizer)
                && cfg.index_type == crate::dsl::BinaryIndexType::Ivf
            {
                let index = crate::structures::BinaryIvfIndex::build(
                    quantizer,
                    cfg.ivf_routing,
                    crate::structures::vector::index::BinarySpill::for_config(cfg),
                    &builder.vectors,
                    &builder.doc_ids,
                )
                .map_err(crate::Error::Io)?;
                crate::structures::vector::index::report_binary_build_quality(
                    schema.index_label(),
                    field_id,
                    &index,
                );
                let blob_offset = current_offset;
                let mut output = &mut *writer;
                let blob_len = crate::segment::ann_disk::write_built_binary_ivf(
                    &index,
                    cfg.ivf_routing,
                    cfg.prefix_bytes(),
                    &mut output,
                    Some(&mut locations),
                )
                .map_err(crate::Error::Io)?;
                ann_len = Some(blob_len);
                current_offset = current_offset.checked_add(blob_len).ok_or_else(|| {
                    crate::Error::Internal("binary IVF output offset exceeds u64".into())
                })?;
                toc.push(DenseVectorTocEntry {
                    field_id,
                    index_type: super::super::ann_build::BINARY_IVF_TYPE,
                    offset: blob_offset,
                    size: blob_len,
                });
                drop(index);
                let pad = (8 - (current_offset % 8)) % 8;
                if pad > 0 {
                    writer.write_all(&[0u8; 8][..pad as usize])?;
                    current_offset = current_offset.checked_add(pad).ok_or_else(|| {
                        crate::Error::Internal("vector output padding exceeds u64".into())
                    })?;
                }
                log::debug!(
                    "[dense_vector_build] index={} field {}: binary IVF built ({} vectors, {} clusters, {})",
                    schema.index_label(),
                    field_id,
                    num_vectors,
                    quantizer.num_clusters,
                    crate::format_bytes(blob_len),
                );
            }
            if let Some(cfg) = binary_config
                && cfg.index_type == crate::dsl::BinaryIndexType::Scann
                && let Some(artifact) =
                    trained.and_then(|trained| trained.scann_artifacts.get(&field_id))
            {
                let doc_count = builder
                    .doc_ids
                    .iter()
                    .map(|&(doc_id, _)| doc_id)
                    .max()
                    .unwrap_or(0)
                    .checked_add(1)
                    .ok_or_else(|| {
                        crate::Error::Corruption("binary ScaNN doc count overflows".into())
                    })?;
                let mut payload_builder = crate::segment::ann_build::BinaryScannPayloadBuilder::new(
                    artifact,
                    cfg.soar.as_ref(),
                );
                payload_builder.add_batch(&builder.doc_ids, &builder.vectors)?;
                let payload = payload_builder.finish(doc_count)?;
                let blob_offset = current_offset;
                let blob_len = crate::segment::ann_disk::write_built_scann(
                    &payload,
                    &mut *writer,
                    Some(&mut locations),
                )
                .map_err(crate::Error::Io)?;
                ann_len = Some(blob_len);
                current_offset = current_offset.checked_add(blob_len).ok_or_else(|| {
                    crate::Error::Internal("binary ScaNN output offset exceeds u64".into())
                })?;
                toc.push(DenseVectorTocEntry {
                    field_id,
                    index_type: super::super::ann_build::SCANN_BINARY_TYPE,
                    offset: blob_offset,
                    size: blob_len,
                });
                let pad = (8 - (current_offset % 8)) % 8;
                if pad > 0 {
                    writer.write_all(&[0u8; 8][..pad as usize])?;
                    current_offset = current_offset.checked_add(pad).ok_or_else(|| {
                        crate::Error::Internal("vector output padding exceeds u64".into())
                    })?;
                }
            }
            exact_size = ann_len
                .map(|ann_len| {
                    locations.write(builder.dim_bits, builder.len(), ann_len, writer, None)
                })
                .transpose()?;
        }
        if let Some(size) = exact_size {
            toc.push(DenseVectorTocEntry {
                field_id,
                index_type: super::super::ann_build::EXACT_LOCATIONS_TYPE,
                offset: current_offset,
                size,
            });
            current_offset = current_offset
                .checked_add(size)
                .ok_or_else(|| crate::Error::Internal("vector lookup offset overflow".into()))?;
            let pad = (8 - current_offset % 8) % 8;
            writer.write_all(&[0u8; 8][..pad as usize])?;
            current_offset += pad;
        } else {
            let data_offset = current_offset;

            FlatVectorData::serialize_binary_from_bits_streaming(
                builder.dim_bits,
                &builder.vectors,
                &builder.doc_ids,
                writer,
            )
            .map_err(crate::Error::Io)?;

            let data_size = u64::try_from(data_size).map_err(|_| {
                crate::Error::Internal("binary flat vector size exceeds u64".into())
            })?;
            current_offset = current_offset
                .checked_add(data_size)
                .ok_or_else(|| crate::Error::Internal("vector output offset exceeds u64".into()))?;
            toc.push(DenseVectorTocEntry {
                field_id,
                index_type: super::super::ann_build::FLAT_TYPE,
                offset: data_offset,
                size: data_size,
            });

            let pad = (8 - (current_offset % 8)) % 8;
            if pad > 0 {
                writer.write_all(&[0u8; 8][..pad as usize])?;
                current_offset = current_offset.checked_add(pad).ok_or_else(|| {
                    crate::Error::Internal("vector output padding exceeds u64".into())
                })?;
            }
        }
    }

    // Write TOC + footer
    write_dense_toc_and_footer(writer, current_offset, &toc)?;

    Ok(())
}
