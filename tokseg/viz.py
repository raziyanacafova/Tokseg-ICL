"""Small helpers for looking at prompts in a notebook."""
from .conditions import build_conditions


def show_tokens(adapter, ids, sep="|"):
    """Token sequence as text with a separator between tokens (spaces shown as '·')."""
    return sep.join(adapter.token_bytes(i).decode("utf-8", "replace").replace(" ", "·").replace("\n", "↵") for i in ids)


def show_conditions(adapter, prompt, alpha=0.5, key=("demo",)):
    """Print every condition of one prompt so you can see exactly what changes."""
    for c in build_conditions(adapter, prompt, [alpha], key):
        print(f"--- {c.cond} (alpha={c.alpha}, {len(c.ids)} tokens, +{c.meta.get('n_added', 0)})")
        print(show_tokens(adapter, c.ids))
        print()
