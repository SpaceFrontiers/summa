//! Bound positional I/O by the complete intersection of a selective phrase.
use super::*;

pub(super) async fn load(
    reader: &SegmentReader,
    field: Field,
    terms: &[Vec<u8>],
    options: &super::super::ScorerOptions,
) -> crate::Result<Option<Vec<(BlockPostingList, TermPositions)>>> {
    let mut rarest = u32::MAX;
    if reader.has_lazy_positions() {
        for term in terms {
            let df = reader.text_doc_freq(field, term).await?;
            if df == 0 || options.stop_if_expired() {
                return Ok(None);
            }
            rarest = rarest.min(df);
        }
    }
    let mut data = Vec::with_capacity(terms.len());
    if rarest > 256 || terms.len() > 16 || reader.has_text_mapping(field) {
        for term in terms {
            let (postings, positions) = futures::join!(
                reader.get_postings(field, term),
                reader.get_positions(field, term)
            );
            match (postings?, positions?) {
                (Some(p), Some(pos)) => data.push((p, pos)),
                _ => return Ok(None),
            }
        }
        return Ok(Some(data));
    }
    let mut lists = Vec::with_capacity(terms.len());
    for term in terms {
        let Some(list) = reader.get_postings(field, term).await? else {
            return Ok(None);
        };
        lists.push(list);
    }
    // Keep original list statistics, offsets and order for the ordinary scorer.
    let lead = lists.iter().min_by_key(|l| l.doc_count()).unwrap();
    let mut docs = Vec::with_capacity(rarest as usize);
    {
        let mut iter = lead.iterator();
        while iter.doc() != TERMINATED {
            if docs.len() >= 256 {
                return Err(crate::Error::Corruption(
                    "phrase lead exceeds dictionary frequency".into(),
                ));
            }
            docs.push(iter.doc());
            iter.advance();
        }
    }
    for list in &lists {
        let mut iter = list.iterator();
        docs.retain(|&doc| iter.seek(doc) == doc);
        reader.check_posting_integrity()?;
        if docs.is_empty() || options.stop_if_expired() {
            return Ok(None);
        }
    }
    let mut spans = Vec::with_capacity(docs.len());
    for (term, list) in terms.iter().zip(lists) {
        spans.clear();
        if list.has_position_cursors() {
            let mut it = list.iterator();
            for &doc in &docs {
                if it.seek(doc) != doc {
                    return Err(crate::Error::Corruption(
                        "inconsistent phrase candidate".into(),
                    ));
                }
                spans.push(it.position_range());
            }
        }
        let Some(positions) = reader.positions_for_candidates(field, term, &spans).await? else {
            return Ok(None);
        };
        data.push((list, positions));
    }
    Ok(Some(data))
}
