# Reference logos (optional similarity viewer)

Each reference is `<id>.png` + `<id>.json` (brand, origin, captured date, variant,
right to use, `verified_official`, expected orientation, transparency).

Register only images you have the right to use, with a documented origin:

    python scripts/add_reference.py logo.png --id acme-2024 --brand Acme \
        --origin "Acme press kit, downloaded 2026-01-10" --right-to-use "press-kit licence, academic use"

`python scripts/prepare_demo.py` registers a few dataset "Genuine" images, labelled
`verified_official: false`. Reference images are git-ignored (trademark assets).
