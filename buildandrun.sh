# Copy model to Ollama registry location
cp ./models/go_thinker.gguf ~/.ollama/models/blobs/

# Build custom model
ollama create go-thinker -f Modelfile

# Test
ollama run go-thinker "Write a concurrent rate limiter in Go with backoff"