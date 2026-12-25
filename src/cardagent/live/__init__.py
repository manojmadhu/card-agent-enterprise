"""Live requests: validations in progress (and just finished), shared by every API worker and replica
through Qdrant, so the console can show a running request after leaving the Validate page or signing in
afresh. Observes the pipeline through its trace callback; results are unchanged."""
