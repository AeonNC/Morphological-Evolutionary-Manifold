# SOP: Topology Analysis

## 1. Purpose
This SOP defines the procedure for topological data analysis.

## 2. Scope
All topology analysis must follow this procedure.

## 3. Procedure

### Step 1: Embedding Validation
1. Verify embeddings are frozen and traceable.
2. Verify no NaN/Inf in embeddings.
3. Verify minimum 30 cells per group.
4. Verify maximum 1000 cells per group.
5. If any check fails, **STOP**.

### Step 2: PCA
1. Fit PCA on training data only.
2. Use 64 components.
3. Record PCA parameters.

### Step 3: Persistent Homology
1. Use Gudhi default.
2. Use Vietoris-Rips filtration.
3. Compute H0 and H1.
4. H2 optional.
5. Record all parameters.

### Step 4: MCDS Computation
1. Compute all 5 MCDS components.
2. Use equal weights by default.
3. Fit normalization on training only.
4. Lock weights before test.
5. Report all components separately.

### Step 5: Stability Analysis
1. Run bootstrap analysis.
2. Run split-half reliability.
3. Run seed/sample/PCA/distance/stain/backbone/filtration sensitivity.
4. Report all sensitivity results.

## 4. Fail-Closed Rules
- If embeddings are not frozen, **STOP**.
- If NaN/Inf in embeddings, **STOP**.
- If PCA fit on test, **STOP**.
- If weights not locked before test, **STOP**.
- No biological clone claim without paired molecular validation.
- No silent fallback.

## 5. Records
- Topology parameters
- Persistence diagrams
- MCDS components
- Stability report
