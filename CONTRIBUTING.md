# Contributing

Bug reports, questions and pull requests are welcome.

## Reporting a problem

Open a GitHub issue that describes what you ran, what you expected and what happened, with the error output and your
operating system, Python and Node.js versions. For security problems, follow [SECURITY.md](SECURITY.md) instead.

## Making a change

1. Set up the project as described in the [README](README.md).
2. Keep each pull request to one change, and describe what it changes and why.
3. Run the tests and the frontend build before opening the pull request:
   ```
   python -m pytest backend/tests
   npm --prefix frontend run build
   ```
4. Do not commit the dataset, patient uploads, API keys or `.env` files.

Changes that affect the research pipeline in `backend/research/` should leave the saved results in
`backend/evaluation/results/` unchanged, or explain in the pull request why they change.

By contributing, you agree that your contributions are released under the MIT licence of this project.
