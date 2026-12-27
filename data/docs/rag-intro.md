# Retrieval-Augmented Generation (sample document)

Retrieval-augmented generation (RAG) is a technique where a language model answers a question using passages retrieved from a document collection, instead of relying only on what it memorized during training.

A RAG system has two stages. In the ingestion stage, documents are split into chunks, each chunk is converted into an embedding vector, and the vectors are stored in a vector database. In the query stage, the question is embedded with the same model, the database returns the chunks whose vectors are closest to the question's vector, and those chunks are placed into the prompt so the model can answer from them.

Citing the retrieved chunks lets a reader check every claim against its source. A common failure is a model that cites a source which does not actually support the claim, which is why evaluation of citation accuracy matters.

This file is a placeholder so the project works on first run. Replace it with your own documents.
