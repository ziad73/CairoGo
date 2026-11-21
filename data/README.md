# Local data (not committed)

Unpack your team's pack here:

```text
data/
└── CairoGo_pack_vXX/
    ├── trips.csv
    ├── recent_labelled.csv
    ├── holdout_inputs.csv
    ├── customers.csv
    ├── drivers.csv
    ├── zones.csv
    ├── data_dictionary.md
    ├── policy_notes.md
    └── PACK_VERSION.json
```

Also unpack the shared materials if you want them locally:

```text
data/CairoGo_common/
```

Rules:

- `data/` is gitignored and must never appear in the submission ZIP.
- The pack version is the **leader's** `last4 % 25`.
- Check `PACK_VERSION.json` before starting work.
