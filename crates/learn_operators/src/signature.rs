//! bind ordered fitted metadata and check the inference request before evaluating it.

use std::collections::HashSet;

/// One declared input coordinate. The declaration owns its name and closed bounds.
pub struct Input<'a> {
    pub name: &'a str,
    pub lower: f64,
    pub upper: f64,
}

/// Borrowed view of the learned response's one ordered declaration.
pub struct Signature<'a> {
    pub inputs: &'a [Input<'a>],
    pub outputs: &'a [&'a str],
}

fn checked_names<'a>(kind: &str, names: impl Iterator<Item = &'a str>) -> Result<(), String> {
    let mut seen = HashSet::new();
    for name in names {
        if name.trim().is_empty() || !seen.insert(name) {
            return Err(format!(
                "learned {kind} name {name:?} is empty or duplicated; fix the response signature"
            ));
        }
    }
    Ok(())
}

fn same_order<'a>(
    kind: &str,
    names: impl ExactSizeIterator<Item = &'a str>,
    fitted: &[&str],
) -> Result<(), String> {
    if names.len() != fitted.len() {
        return Err(format!(
            "learned {kind} count differs from the fitted artifact: {} declared, {} fitted; bind the matching artifact",
            names.len(),
            fitted.len()
        ));
    }
    for (declared, &actual) in names.zip(fitted) {
        if declared != actual {
            return Err(format!(
                "learned {kind} {declared:?} is fitted as {actual:?} at the same position; bind the matching ordered artifact"
            ));
        }
    }
    Ok(())
}

impl Signature<'_> {
    /// Verify the declaration against the existing verified fitted-artifact metadata.
    ///
    /// # Errors
    /// Refuses missing or duplicate names, wrong column order, invalid bounds or a declaration outside the fit.
    pub fn bind(&self, fitted_inputs: &[Input<'_>], fitted_outputs: &[&str]) -> Result<(), String> {
        if self.inputs.is_empty() || self.outputs.is_empty() {
            return Err("declare at least one learned input and one output".into());
        }
        checked_names("input", self.inputs.iter().map(|input| input.name))?;
        checked_names("output", self.outputs.iter().copied())?;
        let fitted_names: Vec<_> = fitted_inputs.iter().map(|input| input.name).collect();
        same_order(
            "input",
            self.inputs.iter().map(|input| input.name),
            &fitted_names,
        )?;
        same_order("output", self.outputs.iter().copied(), fitted_outputs)?;
        for (input, fit) in self.inputs.iter().zip(fitted_inputs) {
            if ![input.lower, input.upper, fit.lower, fit.upper]
                .iter()
                .all(|x| x.is_finite())
                || input.lower > input.upper
                || fit.lower > fit.upper
                || input.lower < fit.lower
                || input.upper > fit.upper
            {
                return Err(format!(
                    "learned input {:?} has invalid bounds or exceeds its fitted envelope; use a bounded declaration inside the fit",
                    input.name
                ));
            }
        }
        Ok(())
    }

    /// Check the named, ordered query and its finite values before Rust inference.
    ///
    /// # Errors
    /// Refuses unexpected names, widths, or a nonfinite or outside-envelope coordinate.
    pub fn check_query(&self, names: &[&str], values: &[f64]) -> Result<(), String> {
        same_order(
            "query input",
            self.inputs.iter().map(|input| input.name),
            names,
        )?;
        if values.len() != self.inputs.len() {
            return Err("supply exactly one value per declared learned input".into());
        }
        for (input, &value) in self.inputs.iter().zip(values) {
            if !(input.lower..=input.upper).contains(&value) {
                return Err(format!(
                    "learned query input {:?} value {value} is outside [{}, {}]; use a finite in-domain value",
                    input.name, input.lower, input.upper
                ));
            }
        }
        Ok(())
    }
}
