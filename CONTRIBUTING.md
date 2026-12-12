# Contributing

Contributions are welcome: bug reports, documentation fixes, new baseline models, new explained rules and new test scenarios.

## Ground rules

- **No real data.** Never include real payment, vendor, provider, patient or claims records in an issue, pull request, test or example. Use the synthetic generators.
- **Keep outputs honest.** A report must say what was measured and what was not. An alert is a screening lead, never a finding. New features that produce output for reviewers should carry the same plain statement of limits that the existing reports do.
- **Explain every alert.** A new rule needs a plain-language explanation, the figures behind it, what a reviewer should check, and the ordinary explanations that commonly account for the pattern.
- **No look-ahead.** A feature or rule that scores a transaction may use only that transaction and earlier ones. Add a test that shows it.
- **Reproducible by default.** Output files carry no timestamps and randomness is seeded.

## Development set-up

```
python -m pip install -e ".[dev]"
python -m pytest
```

To regenerate the example outputs after a change, run the commands in the README's quick start with `examples/...` as the output folders, and include the regenerated files in the same pull request.

## Pull requests

- One change per pull request, with tests.
- Describe what the change does and how you checked it.
- If a change alters any number in an example report, say why.
