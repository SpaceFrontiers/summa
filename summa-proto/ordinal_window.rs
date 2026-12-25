// Included alongside the generated protocol types in both server and broker.
/// Most ordinals an ordinal window keeps per hit before widening.
const MAX_ORDINAL_WINDOW_TOP: u32 = 64;
/// Most neighbours an ordinal window adds on each side.
const MAX_ORDINAL_WINDOW_RADIUS: u32 = 16;

pub fn validate_ordinal_window(
    window: &OrdinalWindow,
    fields_to_load: &[String],
) -> Result<(), tonic::Status> {
    if window.fields.is_empty() {
        return Err(tonic::Status::invalid_argument(
            "SearchRequest.ordinal_window.fields must name at least one field",
        ));
    }
    if let Some(field) = window
        .fields
        .iter()
        .find(|field| !fields_to_load.contains(field))
    {
        return Err(tonic::Status::invalid_argument(format!(
            "SearchRequest.ordinal_window.fields entry '{field}' must also be in fields_to_load"
        )));
    }
    if !(1..=MAX_ORDINAL_WINDOW_TOP).contains(&window.top) {
        return Err(tonic::Status::invalid_argument(format!(
            "SearchRequest.ordinal_window.top must be 1..={MAX_ORDINAL_WINDOW_TOP} (got {})",
            window.top
        )));
    }
    if window.radius > MAX_ORDINAL_WINDOW_RADIUS {
        return Err(tonic::Status::invalid_argument(format!(
            "SearchRequest.ordinal_window.radius must be at most {MAX_ORDINAL_WINDOW_RADIUS} (got {})",
            window.radius
        )));
    }
    Ok(())
}

/// Ordinals an [`OrdinalWindow`] keeps for one hit, ascending: the `top`
/// best-scoring distinct ordinals (ties: lower ordinal first), each widened by
/// `radius` on both sides.
pub fn window_ordinals(scores: &[OrdinalScore], top: u32, radius: u32) -> Vec<u32> {
    let by_score = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1);
    let mut ranked: Vec<(u32, f32)> = scores.iter().map(|row| (row.ordinal, row.score)).collect();
    // The best score of an ordinal comes first and survives.
    ranked.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| by_score(a, b)));
    ranked.dedup_by_key(|row| row.0);
    ranked.sort_unstable_by(|a, b| by_score(a, b).then(a.0.cmp(&b.0)));
    let mut kept: Vec<u32> = ranked
        .into_iter()
        .take(top as usize)
        .flat_map(|(ordinal, _)| ordinal.saturating_sub(radius)..=ordinal.saturating_add(radius))
        .collect();
    kept.sort_unstable();
    kept.dedup();
    kept
}

#[cfg(test)]
mod ordinal_window_tests {
    use super::*;

    fn scores(rows: &[(u32, f32)]) -> Vec<OrdinalScore> {
        rows.iter()
            .map(|&(ordinal, score)| OrdinalScore { ordinal, score })
            .collect()
    }

    #[test]
    fn keeps_the_best_ordinals_and_their_neighbours() {
        let rows = scores(&[(40, 0.9), (3, 0.2), (0, 0.5), (41, 0.1), (900, 0.8)]);
        assert_eq!(
            window_ordinals(&rows, 2, 1),
            vec![39, 40, 41, 899, 900, 901]
        );
        assert_eq!(window_ordinals(&rows, 3, 0), vec![0, 40, 900]);
    }

    #[test]
    fn counts_each_ordinal_once_at_its_best_score() {
        // Branches report the same ordinal separately; it must not take two
        // of the `top` slots or lose to a weaker ordinal.
        let rows = scores(&[(7, 0.1), (5, 0.6), (7, 0.9), (2, 0.6)]);
        assert_eq!(window_ordinals(&rows, 2, 0), vec![2, 7]);
    }

    #[test]
    fn no_scores_keep_nothing() {
        assert!(window_ordinals(&[], 5, 2).is_empty());
    }
}
