from mem.cli import app
for c in app.registered_commands:
    print(repr(c.name), "->", getattr(c.callback, "__name__", None))
