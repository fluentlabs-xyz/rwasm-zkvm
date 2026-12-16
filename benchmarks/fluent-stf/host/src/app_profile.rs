//! Bounds assumed by the pinned App 100-bit parameter constructor.
use anyhow::{ensure, Result};
use openvm_stark_backend::keygen::types::MultiStarkVerifyingKey;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct AppProfile {
    pub airs: usize,
    pub max_constraints_per_air: usize,
    pub max_interactions_per_air: usize,
    pub total_columns: usize,
}
pub fn validate_air_count(airs: usize) -> Result<()> {
    ensure!(
        airs <= 100,
        "App 100-bit profile admits at most 100 AIRs; configured {airs}"
    );
    Ok(())
}
impl AppProfile {
    pub fn validate(&self) -> Result<()> {
        validate_air_count(self.airs)?;
        ensure!(
            self.max_constraints_per_air <= 5000,
            "App profile exceeds 5000 constraints per AIR"
        );
        ensure!(
            self.max_interactions_per_air <= 1000,
            "App profile exceeds 1000 interactions per AIR"
        );
        ensure!(
            self.total_columns <= 30000,
            "App profile exceeds 30000 trace columns"
        );
        Ok(())
    }
}
pub fn validate_vk(vk: &MultiStarkVerifyingKey<openvm_sdk::SC>) -> Result<AppProfile> {
    let profile = AppProfile {
        airs: vk.inner.per_air.len(),
        max_constraints_per_air: vk
            .inner
            .per_air
            .iter()
            .map(|a| a.symbolic_constraints.constraints.num_constraints())
            .max()
            .unwrap_or(0),
        max_interactions_per_air: vk
            .inner
            .per_air
            .iter()
            .map(|a| a.symbolic_constraints.interactions.len())
            .max()
            .unwrap_or(0),
        total_columns: vk
            .inner
            .per_air
            .iter()
            .map(|a| a.params.width.total_width())
            .sum(),
    };
    profile.validate()?;
    Ok(profile)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn boundary() -> AppProfile {
        AppProfile {
            airs: 100,
            max_constraints_per_air: 5000,
            max_interactions_per_air: 1000,
            total_columns: 30000,
        }
    }
    #[test]
    fn accepts_the_published_profile_boundary() {
        assert!(boundary().validate().is_ok());
    }
    #[test]
    fn rejects_each_dimension_above_the_profile_boundary() {
        let mut p = boundary();
        p.airs += 1;
        assert!(p.validate().is_err());
        let mut p = boundary();
        p.max_constraints_per_air += 1;
        assert!(p.validate().is_err());
        let mut p = boundary();
        p.max_interactions_per_air += 1;
        assert!(p.validate().is_err());
        let mut p = boundary();
        p.total_columns += 1;
        assert!(p.validate().is_err());
        assert!(validate_air_count(141).is_err());
    }
}
