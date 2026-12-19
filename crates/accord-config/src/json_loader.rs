//! Strict JSON loader feeding the exact same [`ClusterConfig`] / [`NormalizedCluster`]
//! validation pipeline, including duplicate-key and legacy `[nodes]` rejection.

use crate::schema::ClusterConfig;
use anyhow::{Context, bail};
use serde::de::{DeserializeSeed, MapAccess, SeqAccess, Visitor};
use std::collections::BTreeSet;
use std::fmt;

/// Parse a JSON cluster config with strict duplicate-key rejection, unknown-field rejection,
/// and legacy `nodes` migration diagnostics.
pub fn parse_accord_json(src: &str) -> anyhow::Result<ClusterConfig> {
    let src = src.strip_prefix('\u{feff}').unwrap_or(src);
    // First pass: verify no duplicate keys anywhere in the JSON document and detect legacy `nodes`.
    let mut de = serde_json::Deserializer::from_str(src);
    let root_keys = RootProbe.deserialize(&mut de).context("invalid JSON syntax or duplicate key")?;
    de.end().context("trailing tokens after JSON document")?;
    if root_keys.contains("nodes") {
        bail!(
            "legacy `nodes` JSON schema is removed in Accord v0.1; \
             migrate to `cluster`, `islands`, and `groups`"
        );
    }
    serde_json::from_str::<ClusterConfig>(src).context("failed to deserialize Accord JSON config")
}

struct RootProbe;

impl<'de> DeserializeSeed<'de> for RootProbe {
    type Value = BTreeSet<String>;

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        struct RootMapVisitor;
        impl<'de> Visitor<'de> for RootMapVisitor {
            type Value = BTreeSet<String>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object at top level")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut seen = BTreeSet::new();
                while let Some(key) = map.next_key::<String>()? {
                    if !seen.insert(key.clone()) {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate JSON key {key:?} at root"
                        )));
                    }
                    map.next_value_seed(DupKeyChecker { depth: 1 })?;
                }
                Ok(seen)
            }
        }
        deserializer.deserialize_map(RootMapVisitor)
    }
}

struct DupKeyChecker {
    depth: usize,
}

impl<'de> DeserializeSeed<'de> for DupKeyChecker {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        if self.depth > 64 {
            return Err(serde::de::Error::custom("JSON nesting depth exceeded"));
        }
        deserializer.deserialize_any(DupKeyVisitor { depth: self.depth })
    }
}

struct DupKeyVisitor {
    depth: usize,
}

impl<'de> Visitor<'de> for DupKeyVisitor {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any valid JSON value")
    }

    fn visit_bool<E>(self, _v: bool) -> Result<(), E> {
        Ok(())
    }
    fn visit_i64<E>(self, _v: i64) -> Result<(), E> {
        Ok(())
    }
    fn visit_u64<E>(self, _v: u64) -> Result<(), E> {
        Ok(())
    }
    fn visit_f64<E>(self, _v: f64) -> Result<(), E> {
        Ok(())
    }
    fn visit_str<E>(self, _v: &str) -> Result<(), E> {
        Ok(())
    }
    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq.next_element_seed(DupKeyChecker { depth: self.depth + 1 })?.is_some() {}
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let mut seen = BTreeSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !seen.insert(key.clone()) {
                return Err(serde::de::Error::custom(format!(
                    "duplicate JSON key {key:?}"
                )));
            }
            map.next_value_seed(DupKeyChecker { depth: self.depth + 1 })?;
        }
        Ok(())
    }
}
