# Security Policy

## Reporting a vulnerability

This repository (`TheApathy/hyperflare-recipes`) is a community fork of
`local-inference-lab/hyperflare-recipes`.

- **Vulnerabilities specific to this fork:** report them privately using
  [GitHub Private Vulnerability Reporting](https://github.com/TheApathy/hyperflare-recipes/security/advisories/new).
- **Vulnerabilities affecting upstream Hyperflare Recipes or Flare:** report them
  privately to the
  [NVIDIA Product Security Incident Response Team (PSIRT)](https://www.nvidia.com/en-us/security/report-vulnerability/)
  via the vulnerability disclosure program linked on that page, or email
  [psirt@nvidia.com](mailto:psirt@nvidia.com) encrypted with the NVIDIA public PGP key.

Do not disclose security vulnerabilities in public GitHub issues, discussions,
or pull requests.

Include the affected Flare version or commit, relevant configuration, a
description of the vulnerability and its potential impact, and reproduction
steps or proof-of-concept code.

See [NVIDIA's PSIRT policies](https://www.nvidia.com/en-us/security/psirt-policies/)
for information about vulnerability handling and disclosure.

## Model core integrity

Flare core signatures authenticate metadata and stored executable bytes. Executable
resources use one zstd level-3 frame per resource; compression is not encryption and
provides no confidentiality. The accepted publisher namespace must exactly match the
signed namespace. Treat signed cores as executable input, not sandboxed code.
