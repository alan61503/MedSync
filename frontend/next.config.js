/** @type {import('next').NextConfig} */
module.exports = {
  // The repo root also has a package-lock.json (for `concurrently`); pin tracing to this app.
  outputFileTracingRoot: __dirname,
};
