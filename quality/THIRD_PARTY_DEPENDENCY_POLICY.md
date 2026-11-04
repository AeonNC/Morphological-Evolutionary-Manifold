# MEM Third-Party Dependency Policy

## 1. Purpose

This Third-Party Dependency Policy defines how MEM manages third-party dependencies to ensure security, reproducibility, and license compliance.

## 2. Dependency Principles

1. **Pin all dependencies:** Exact versions in `requirements.txt`.
2. **Hash verification:** Verify package hashes where possible.
3. **SBOM:** Generate Software Bill of Materials.
4. **Vulnerability scanning:** Regular scans for known vulnerabilities.
5. **License compliance:** All dependencies must have compatible licenses.

## 3. Dependency Categories

| Category | Examples | Policy |
|----------|----------|--------|
| **Core** | torch, torchvision, numpy | Pin exact version |
| **CV** | opencv, albumentations, ultralytics | Pin exact version |
| **TDA** | gudhi, umap-learn | Pin exact version |
| **Config** | pydantic, pyyaml | Pin exact version |
| **Dev** | pytest, ruff, black | Pin exact version |

## 4. Dependency Approval Process

1. **Propose:** Engineer proposes new dependency.
2. **Review:** Security + Legal review.
3. **Approve:** QA Lead approval.
4. **Add:** Add to requirements.txt with exact version.
5. **Test:** Verify no conflicts.
6. **Document:** Update SBOM.

## 5. Vulnerability Management

| Severity | Response Time | Action |
|----------|---------------|--------|
| **Critical** | 24 hours | Update immediately |
| **High** | 1 week | Update + test |
| **Medium** | 1 month | Plan update |
| **Low** | Next release | Document |

## 6. License Compliance

| License | Allowed | Notes |
|---------|---------|-------|
| MIT | Yes | Permissive |
| Apache 2.0 | Yes | Permissive |
| BSD | Yes | Permissive |
| GPL | Case-by-case | Copyleft |
| AGPL | No | Strong copyleft |
| Proprietary | No | Not allowed |

## 7. SBOM

The SBOM is generated at each release and includes:
- Package name
- Version
- License
- Hash
- Vulnerability status

## 8. Review

| Review | Frequency | Owner |
|--------|-----------|-------|
| Dependency list | Per release | MLOps Engineer |
| Vulnerability scan | Weekly | Cybersecurity Engineer |
| License compliance | Per release | Legal |
