# Coding standards (for review)

Formatting, imports, pyflakes rules and the `config_manager` import ban are enforced by pre-commit and the
test suite; this file holds the judgement calls only.

## Promoting a constant to configuration
When a hard-coded value becomes a config key or parameter, trace every branch the new values make
reachable, including branches that were dead while the value was fixed. Each newly reachable branch needs
working inputs (for example a fallback for a `None` default) and a test.

## Behaviour changes
A change that alters planned trajectories, costs or clustering results is listed in `CHANGELOG.md` under
"Behaviour changes", together with the configurations it affects.
