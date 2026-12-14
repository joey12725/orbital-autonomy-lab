//! Named cases selected by string parameters.
//!
//! A string value in `scenario.params` selects a case: `hidden = "late"` merges the table
//! `scenario.cases.hidden.late` into the scenario block before anything else is read. Tables
//! merge key by key, arrays append, other values replace. Parameters merge in name order, so
//! the result does not depend on the order the manifest lists them in. The `cases` table is
//! removed after merging. Because the selection is a parameter, `--set hidden=late` changes the
//! scenario digest like any other override.

use toml::Value;

/// The scenario block with every selected case merged in and `cases` removed.
pub fn apply(scenario: &Value) -> Result<Value, String> {
    let Some(t) = scenario.as_table() else {
        return Ok(scenario.clone());
    };
    let mut out = t.clone();
    let cases = out.remove("cases");
    let selected: Vec<(String, String)> = t
        .get("params")
        .and_then(Value::as_table)
        .map(|p| {
            p.iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                .collect()
        })
        .unwrap_or_default();
    let mut names = selected;
    names.sort();
    for (param, value) in names {
        let case = cases
            .as_ref()
            .and_then(|c| c.get(&param))
            .and_then(|c| c.get(&value))
            .ok_or_else(|| {
                format!("parameter `{param}` selects case `{value}`, which is not defined")
            })?;
        let Some(case) = case.as_table() else {
            return Err(format!("case `{param}.{value}` must be a table"));
        };
        merge(&mut out, case);
    }
    Ok(Value::Table(out))
}

fn merge(into: &mut toml::Table, from: &toml::Table) {
    for (k, v) in from {
        match (into.get_mut(k), v) {
            (Some(Value::Table(a)), Value::Table(b)) => merge(a, b),
            (Some(Value::Array(a)), Value::Array(b)) => a.extend(b.iter().cloned()),
            _ => {
                into.insert(k.clone(), v.clone());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_cases_merge_and_unselected_do_not() {
        let v: Value = toml::from_str(
            r#"
            params = { hidden = "late", n = 3 }
            [protocol]
            lease = 2
            [[private.faults]]
            at_s = 1
            [cases.hidden.late]
            protocol = { query_timeout_s = 50 }
            private = { injections = [{ effect = "drop" }] }
            [cases.hidden.receipt]
            protocol = { lease = 9 }
            "#,
        )
        .unwrap();
        let out = apply(&v).unwrap();
        assert!(out.get("cases").is_none());
        assert_eq!(out["protocol"]["lease"].as_integer(), Some(2));
        assert_eq!(out["protocol"]["query_timeout_s"].as_integer(), Some(50));
        assert_eq!(out["private"]["faults"].as_array().unwrap().len(), 1);
        assert_eq!(out["private"]["injections"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn an_undefined_case_is_an_error() {
        let v: Value = toml::from_str("params = { hidden = \"nope\" }").unwrap();
        assert!(apply(&v).is_err());
    }
}
