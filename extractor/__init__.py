"""MedChem multi-agent extractor.

Pipeline: PDF → (MolAgent ∥ BioAgent ∥ SynAgent) → SARAgent → ReviewerAgent
          → SQLite. KnowledgeIntegrationAgent runs separately across papers
          → MemPalace.

See EXPLORATION.md for design notes.
"""
