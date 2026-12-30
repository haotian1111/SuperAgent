TOOL_GUIDE = """Both raw columns and an offline contextual feature tool are available. Import
from vector_bank import encode. encode(X[col]) returns a float32 matrix of shape (n_rows,512)
for raw values of this field, in the original row order. Only pass the original scalar values
of one raw column (no concatenation, lowercasing or invented strings). Distinct values are
encoded independently with an officially permitted Qwen3-8B forward pass; no target labels or
cross-row information were used. It is legitimate to run this exact same API on fit and predict
rows. Consider supervised contextual geometric features and relevant relationships between fields,
and retain complementary raw information when warranted. You design the preprocessing, relationships,
estimator, training objective and model selection. No extra network calls or external files."""
