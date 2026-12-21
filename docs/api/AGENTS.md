# QuadMath API documentation maintenance

Follow the [documentation guidance](../AGENTS.md). Compare each package-level
name with the exact [`quadmath.__all__`](../../src/quadmath/__init__.py) and
its source module before changing the index. Preserve the distinction between
wheel imports, concrete module helpers, and checkout-owned document scripts.

Use the [canonical chapters](../chapters/README.md) for mathematical details.
Check units, exact versus floating results, error behavior, and output effects
against code and the [source module guide](../../src/README.md). Use the
[development workflow](../workflow.md) for the matching local gates.
