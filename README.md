# JsMiniLLM

JsMiniLLM is an educational, browser-based mini LLM built in plain JavaScript.
It demonstrates the core components of a Transformer and a real training loop
in a visual, hands-on way.

## Overview

This project is designed to bridge theory and practice. You can train a small
word-level Transformer on your own text and watch loss/perplexity evolve.
Everything runs in the browser with no build step.

## Features

- Word-level tokenizer with vocabulary building
- Multi-head self-attention, feed-forward blocks, and layer normalization
- Backpropagation with Adam optimizer and learning rate scheduling
- Mini-batch training and dropout
- Live charts for loss and perplexity
- Text generation with sampling strategies (greedy, temperature, top-k)

## Project Structure

- src/Index.html: Demo UI and training controls
- src/js/main.js: Full model implementation and training loop
- src/documentation/: Component-by-component documentation pages
- src/css/: Styling for the demo and docs

## Getting Started

1. Clone the repository.
2. Open src/Index.html in your browser.

If you prefer a local server, you can use one of these:

```bash
# Python
python -m http.server

# Node
npx serve
```

Then open http://localhost:8000/src/Index.html

## Using the Demo

1. Paste or edit the training corpus.
2. Adjust model settings (embedding size, heads, layers, context window).
3. Click Start Training to watch metrics and logs update in real time.
4. Generate text after training finishes.

## Documentation

Open src/documentation/Index.html for the overview and links to each component.

## Notes and Limitations

- Word-level tokens (not subword/BPE)
- Small context window for demo purposes
- Simplified components to keep the math approachable

## License

See LICENSE for details.
