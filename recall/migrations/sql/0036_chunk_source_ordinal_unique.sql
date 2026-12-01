-- recall:concurrent-index recall_chunks_v1_source_ordinal_uidx
-- One chunk per (source, ordinal) in a generation. The indexer already writes it so (an ordinal is
-- a chunk's position in its file, and a re-index replaces a source's rows), and ordinal neighbour
-- lookups assume it; this makes the database refuse a second chunk at a taken position.
CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS recall_chunks_v1_source_ordinal_uidx
    ON recall_chunks_v1 (tenant_id, generation_id, source_uri, chunk_ordinal);
