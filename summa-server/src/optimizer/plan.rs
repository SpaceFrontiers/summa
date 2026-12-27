//! Optional, local operator requests. Files never supply payload paths.
use std::collections::HashSet;
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, ensure};

const MAX_PLAN_BYTES: u64 = 64 * 1024;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    reserve_mb: u64,
    groups: Vec<HashSet<String>>,
}

#[cfg(unix)]
fn available_bytes(path: &Path) -> Result<u64> {
    let stats = rustix::fs::statvfs(path)?;
    Ok(stats.f_bavail.saturating_mul(stats.f_frsize))
}

#[cfg(not(unix))]
fn available_bytes(_: &Path) -> Result<u64> {
    anyhow::bail!("local compaction plans require Unix filesystem statistics")
}

pub(super) async fn read(
    directory: Option<&Path>,
    data_dir: &Path,
    name: &str,
) -> Result<Option<(Vec<HashSet<String>>, u64)>> {
    let Some(directory) = directory else {
        return Ok(None);
    };
    let path = directory.join(format!("{name}.json"));
    let index = data_dir.join(name);
    tokio::task::spawn_blocking(move || {
        let file = match std::fs::File::open(&path) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        ensure!(
            file.metadata()?.is_file(),
            "expected a regular compaction plan"
        );
        let mut bytes = Vec::new();
        file.take(MAX_PLAN_BYTES + 1).read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() <= MAX_PLAN_BYTES as usize,
            "plan exceeds 64 KiB"
        );
        let plan: Plan = serde_json::from_slice(&bytes).context("invalid compaction plan")?;
        let reserve = plan
            .reserve_mb
            .checked_mul(1024 * 1024)
            .filter(|&n| n > 0)
            .context("reserve_mb must be positive and fit in bytes")?;
        for id in plan.groups.iter().flatten() {
            ensure!(
                id.len() == 32
                    && id
                        .bytes()
                        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
                "expected lowercase 32-digit hex segment ID"
            );
        }
        let limit = available_bytes(&index)?.saturating_sub(reserve);
        Ok(Some((plan.groups, limit)))
    })
    .await?
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn only_explicit_bounded_plans_can_override_automatic_selection() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir(root.join("a")).unwrap();
        let path = root.join("a.json");
        assert!(read(Some(root), root, "a").await.unwrap().is_none());
        for invalid in [
            r#"{"reserve_mb":0,"groups":[]}"#,
            r#"{"reserve_mb":18446744073709551615,"groups":[]}"#,
            r#"{"reserve_mb":1,"groups":[["bad"]]}"#,
            r#"{"reserve_mb":1,"groups":[],"unknown":true}"#,
        ] {
            std::fs::write(&path, invalid).unwrap();
            assert!(read(Some(root), root, "a").await.is_err());
        }
        std::fs::write(&path, vec![b' '; MAX_PLAN_BYTES as usize + 1]).unwrap();
        assert!(read(Some(root), root, "a").await.is_err());
        std::fs::write(
            &path,
            r#"{"reserve_mb":17592186044415,"groups":[["0123456789abcdef0123456789abcdef"]]}"#,
        )
        .unwrap();
        assert!(read(None, root, "a").await.unwrap().is_none());
        let (groups, limit) = read(Some(root), root, "a").await.unwrap().unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(limit, 0);
    }
}
