# Changelog

## December 2026

- Removed post-response suggestion buttons and their layout. Welcome shortcuts and typed product references remain available.
- Product cards accept explicit storefront detail URLs from the catalog and disable navigation when the link is missing.
- The shopping assistant uses the v2 conversation and retrieval pipeline, with Groq key failover and cached multilingual embeddings.
- The persistent allowance is ten successful questions per identity per Cairo day. API clients can attach a request ID for duplicate protection.
- Unchanged catalog refreshes reuse the current index. Catalog updates replace changed prices and remove deleted or explicitly unavailable listings.
