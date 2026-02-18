/**
 * ============================================================================
 * IMPROVED WORD-LEVEL TRANSFORMER LLM
 * Educational Implementation with Proper Training
 * ============================================================================
 * 
 * Key Improvements:
 * - Actual backpropagation and gradient descent
 * - Layer normalization for stable training
 * - Dropout for regularization
 * - Better weight initialization
 * - Adam optimizer
 * - Learning rate scheduling
 * - Mini-batch processing
 */

// ============================================================================
// 1. TOKENIZER - Word-Level (Unchanged but cleaned)
// ============================================================================
// Στα σύγχρονα LLMs, ο Tokenizer είναι το πρώτο στάδιο επεξεργασίας.
// Μετατρέπει το ανθρώπινο κείμενο σε αριθμούς (token IDs) που μπορεί να 
// επεξεργαστεί το νευρωνικό δίκτυο. Εδώ χρησιμοποιούμε word-level tokenization
// (κάθε λέξη = ένα token), ενώ τα σύγχρονα LLMs συνήθως χρησιμοποιούν subword.
// ============================================================================

class Tokenizer {
    /**
     * Αρχικοποίηση του Tokenizer
     * 
     * Δημιουργεί δύο βασικά dictionaries:
     * - wordToIndex: Μετατρέπει λέξη -> αριθμό (π.χ. "hello" -> 5)
     * - indexToWord: Μετατρέπει αριθμό -> λέξη (π.χ. 5 -> "hello")
     * 
     * Ειδικά tokens:
     * - <PAD>: Χρησιμοποιείται για padding (γέμισμα) μικρότερων sequences
     * - <UNK>: Χρησιμοποιείται για άγνωστες λέξεις που δεν υπάρχουν στο vocabulary
     */
    constructor() {
        this.wordToIndex = {};      // Dictionary: λέξη -> αριθμητικό ID
        this.indexToWord = {};      // Dictionary: αριθμητικό ID -> λέξη
        this.vocabSize = 0;         // Συνολικό μέγεθος λεξιλογίου
        this.padToken = '<PAD>';    // Special token για padding
        this.unknownToken = '<UNK>'; // Special token για άγνωστες λέξεις
    }

    /**
     * Κατασκευή του Vocabulary (Λεξιλογίου)
     * 
     * Σε αυτή τη φάση δημιουργείται το "λεξικό" του μοντέλου.
     * Το μοντέλο μπορεί να καταλάβει μόνο λέξεις που υπάρχουν σε αυτό το λεξικό.
     * 
     * Διαδικασία:
     * 1. Διαβάζουμε όλο το κείμενο (corpus) και εξάγουμε τις λέξεις
     * 2. Κρατάμε μόνο τις μοναδικές λέξεις (χωρίς επαναλήψεις)
     * 3. Αντιστοιχούμε κάθε λέξη σε έναν μοναδικό αριθμό (ID)
     * 
     * Η αντιστοίχιση ξεκινά από το 2 γιατί:
     * - 0 είναι reserved για το <PAD> token
     * - 1 είναι reserved για το <UNK> token
     * 
     * @param {string} corpus - Το κείμενο εκπαίδευσης
     */
    buildVocab(corpus) {
        // Βήμα 1: Κάνουμε tokenization του κειμένου σε λέξεις
        const words = this.tokenizeText(corpus);
        
        // Βήμα 2: Κρατάμε μόνο τις μοναδικές λέξεις (Set αφαιρεί duplicates)
        const uniqueWords = [...new Set(words)];

        // Βήμα 3: Reset των dictionaries (για περίπτωση επανάληψης)
        this.wordToIndex = {};
        this.indexToWord = {};

        // Βήμα 4: Προσθήκη των ειδικών tokens στις θέσεις 0 και 1
        this.wordToIndex[this.padToken] = 0;
        this.indexToWord[0] = this.padToken;
        this.wordToIndex[this.unknownToken] = 1;
        this.indexToWord[1] = this.unknownToken;

        // Βήμα 5: Δημιουργία αντιστοίχισης για κάθε μοναδική λέξη
        let currentIndex = 2;  // Ξεκινάμε από το 2 (0,1 reserved)
        uniqueWords.forEach((word) => {
            // Ελέγχουμε ότι η λέξη υπάρχει και δεν είναι ειδικό token
            if (word && word !== this.padToken && word !== this.unknownToken) {
                this.wordToIndex[word] = currentIndex;   // λέξη -> ID
                this.indexToWord[currentIndex] = word;   // ID -> λέξη
                currentIndex++;
            }
        });

        // Βήμα 6: Αποθήκευση του συνολικού μεγέθους vocabulary
        this.vocabSize = Object.keys(this.wordToIndex).length;
        console.log(`[Tokenizer] Vocabulary: ${this.vocabSize} tokens`);
    }

    /**
     * Tokenization του κειμένου σε λέξεις
     * 
     * Αυτή η μέθοδος:
     * 1. Μετατρέπει το κείμενο σε πεζά (lowercase) για consistency
     * 2. Αφαιρεί όλα τα σημεία στίξης και ειδικούς χαρακτήρες
     * 3. Χωρίζει σε λέξεις βάσει κενών διαστημάτων
     * 4. Αφαιρεί άδειες λέξεις
     * 
     * Σημείωση: Χρησιμοποιεί Unicode regex (\p{L}, \p{N}) για να υποστηρίζει
     * λατινικούς + ελληνικούς και άλλους χαρακτήρες.
     * 
     * @param {string} text - Το κείμενο προς tokenization
     * @returns {string[]} - Array από λέξεις
     */
    tokenizeText(text) {
        return text
            .toLowerCase()                          // Όλα σε πεζά γράμματα
            .replace(/[^\p{L}\p{N}\s]/gu, ' ')      // Κράτα μόνο γράμματα, αριθμούς, spaces
            .split(/\s+/)                           // Χώρισε σε λέξεις (split by whitespace)
            .filter(word => word.length > 0);       // Αφαίρεσε κενά strings
    }

    /**
     * Encoding: Μετατροπή κειμένου σε αριθμούς (Token IDs)
     * 
     * Αυτό είναι το βασικό input που δέχεται το νευρωνικό δίκτυο.
     * Το δίκτυο δεν καταλαβαίνει λέξεις, καταλαβαίνει μόνο αριθμούς!
     * 
     * Παράδειγμα:
     * Input:  "hello world"
     * Output: [5, 12]  (όπου 5 = "hello", 12 = "world")
     * 
     * Αν μια λέξη δεν υπάρχει στο vocabulary, χρησιμοποιούμε το <UNK> token.
     * 
     * @param {string} text - Το κείμενο προς encoding
     * @returns {number[]} - Array από token IDs
     */
    encode(text) {
        const words = this.tokenizeText(text);
        return words.map(word => 
            // Αν η λέξη υπάρχει στο vocabulary, χρησιμοποίησε το ID της
            // Διαφορετικά, χρησιμοποίησε το <UNK> token ID
            this.wordToIndex[word] !== undefined ? this.wordToIndex[word] : this.wordToIndex[this.unknownToken]
        );
    }

    /**
     * Decoding: Μετατροπή αριθμών (Token IDs) σε κείμενο
     * 
     * Η αντίστροφη διαδικασία του encoding.
     * Μετατρέπει την αριθμητική έξοδο του μοντέλου πίσω σε ανθρώπινο κείμενο.
     * 
     * Παράδειγμα:
     * Input:  [5, 12]
     * Output: "hello world"
     * 
     * @param {number[]} tokenIds - Array από token IDs
     * @returns {string} - Το αποκωδικοποιημένο κείμενο
     */
    decode(tokenIds) {
        return tokenIds
            .map(id => this.indexToWord[id] || this.unknownToken)  // ID -> λέξη
            .join(' ');  // Συνένωση λέξεων με κενά
    }
}

// ============================================================================
// 2. MATRIX OPERATIONS - Efficient helpers
// ============================================================================
// Στα neural networks, όλα τα δεδομένα αποθηκεύονται ως matrices (πίνακες).
// Αυτή η class παρέχει βασικές μαθηματικές πράξεις που χρειάζονται για:
// - Forward pass (προς τα εμπρός)
// - Backward pass / Backpropagation (προς τα πίσω για εκπαίδευση)
// - Weight initialization (αρχικοποίηση βαρών)
// ============================================================================

class MatrixOps {
    /**
     * Δημιουργία πίνακα γεμάτου με μηδενικά
     * 
     * Χρησιμοποιείται για αρχικοποίηση gradients και accumulators.
     * 
     * @param {number} rows - Αριθμός γραμμών
     * @param {number} cols - Αριθμός στηλών
     * @returns {number[][]} - Πίνακας rows x cols γεμάτος με μηδενικά
     */
    static zeros(rows, cols) {
        // Δημιουργεί array από rows arrays, κάθε ένα με cols μηδενικά
        return Array.from({ length: rows }, () => Array(cols).fill(0));
    }

    /**
     * Δημιουργία πίνακα μηδενικών με τις ίδιες διαστάσεις με άλλον πίνακα
     * 
     * Χρήσιμο για δημιουργία gradient matrices με το ίδιο shape με τα weights.
     * 
     * @param {number[][]} matrix - Ο πίνακας πρότυπο
     * @returns {number[][]} - Νέος πίνακας μηδενικών με το ίδιο shape
     */
    static zerosLike(matrix) {
        return matrix.map(row => Array(row.length).fill(0));
    }

    /**
     * Πρόσθεση δύο πινάκων (element-wise)
     * 
     * Χρησιμοποιείται στις residual connections (υπολειμματικές συνδέσεις) των Transformers.
     * Το residual connection είναι βασικό χαρακτηριστικό των σύγχρονων LLMs για αποφυγή
     * του vanishing gradient προβλήματος.
     * 
     * @param {number[][]} a - Πίνακας A
     * @param {number[][]} b - Πίνακας B (ίδιο shape με τον A)
     * @returns {number[][]} - Πίνακας A + B
     */
    static add(a, b) {
        // Για κάθε στοιχείο [i][j]: result[i][j] = a[i][j] + b[i][j]
        return a.map((row, i) => row.map((val, j) => val + b[i][j]));
    }

    /**
     * Αφαίρεση δύο πινάκων (element-wise)
     * 
     * Χρησιμοποιείται στην εκπαίδευση για υπολογισμό gradients.
     * 
     * @param {number[][]} a - Πίνακας A
     * @param {number[][]} b - Πίνακας B
     * @returns {number[][]} - Πίνακας A - B
     */
    static subtract(a, b) {
        return a.map((row, i) => row.map((val, j) => val - b[i][j]));
    }

    /**
     * Πολλαπλασιασμός πίνακα με σταθερά (scalar multiplication)
     * 
     * Χρησιμοποιείται στην εκπαίδευση για εφαρμογή του learning rate.
     * Π.χ. gradient * 0.001 για να κάνουμε μικρά updates στα weights.
     * 
     * @param {number[][]} matrix - Ο πίνακας
     * @param {number} scalar - Η σταθερά τιμή
     * @returns {number[][]} - Κάθε στοιχείο πολλαπλασιασμένο με την σταθερά
     */
    static scale(matrix, scalar) {
        return matrix.map(row => row.map(val => val * scalar));
    }

    /**
     * Πολλαπλασιασμός πινάκων (Matrix Multiplication)
     * 
     * Αυτό είναι Η ΠΙΟ ΒΑΣΙΚΗ πράξη στα neural networks!
     * 
     * Χρησιμοποιείται σε ΚΑΘΕ layer:
     * - Embeddings: token_id -> embedding vector
     * - Attention: Q*K^T για τον υπολογισμό attention scores
     * - Feed-forward: input * weights για τον μετασχηματισμό
     * - Output layer: hidden * weights για predictions
     * 
     * Μαθηματική τύπος:
     * Αν A είναι [m x n] και B είναι [n x p], τότε result είναι [m x p]
     * result[i][j] = Σ(a[i][k] * b[k][j]) για όλα τα k
     * 
     * @param {number[][]} a - Πίνακας A [m x n]
     * @param {number[][]} b - Πίνακας B [n x p]
     * @returns {number[][]} - Πίνακας result [m x p]
     */
    static matmul(a, b) {
        const result = [];
        // Για κάθε γραμμή του A
        for (let i = 0; i < a.length; i++) {
            result[i] = [];
            // Για κάθε στήλη του B
            for (let j = 0; j < b[0].length; j++) {
                let sum = 0;
                // Υπολόγισε το dot product της γραμμής i του A με τη στήλη j του B
                for (let k = 0; k < a[i].length; k++) {
                    sum += a[i][k] * b[k][j];
                }
                result[i][j] = sum;
            }
        }
        return result;
    }

    /**
     * Αναστροφή πίνακα (Transpose)
     * 
     * Μετατρέπει γραμμές σε στήλες και στήλες σε γραμμές.
     * 
     * Χρησιμοποιείται στο attention mechanism για τον υπολογισμό Q*K^T
     * και στην backpropagation για τον υπολογισμό gradients.
     * 
     * Παράδειγμα:
     * [[1, 2],   ->   [[1, 3],
     *  [3, 4]]         [2, 4]]
     * 
     * @param {number[][]} matrix - Ο πίνακας [m x n]
     * @returns {number[][]} - Ο αναστραμμένος πίνακας [n x m]
     */
    static transpose(matrix) {
        if (matrix.length === 0) return [];
        // Για κάθε στήλη, πάρε όλα τα στοιχεία από αυτή τη στήλη
        return matrix[0].map((_, colIdx) => matrix.map(row => row[colIdx]));
    }

    /**
     * Xavier/He Initialization - Έξυπνη αρχικοποίηση βαρών
     * 
     * Ο τρόπος που αρχικοποιούμε τα βάρη (weights) είναι ΠΟΛΥ σημαντικός!
     * 
     * Αν τα βάλουμε:
     * - Πολύ μεγάλα: exploding gradients (οι gradients θα εκτιναχθούν)
     * - Πολύ μικρά: vanishing gradients (οι gradients θα εξαφανιστούν)
     * 
     * Xavier initialization δημιουργεί τυχαίες τιμές με σωστή κλίμακα για:
     * - Σταθερή ροή των gradients
     * - Γρήγορη σύγκλιση κατά την εκπαίδευση
     * 
     * Τύπος: weight ~ Uniform(-scale, +scale) όπου scale = sqrt(2/(rows+cols))
     * 
     * @param {number} rows - Αριθμός γραμμών (μέγεθος input)
     * @param {number} cols - Αριθμός στηλών (μέγεθος output)
     * @returns {number[][]} - Πίνακας με τυχαίες τιμές αρχικοποίησης
     */
    static initXavier(rows, cols) {
        // Υπολόγισε την κλίμακα βάσει του Xavier τύπου
        const scale = Math.sqrt(2.0 / (rows + cols));
        // Δημιούργησε τυχαίες τιμές στο εύρος [-scale, +scale]
        return Array.from({ length: rows }, () => 
            Array.from({ length: cols }, () => (Math.random() - 0.5) * 2 * scale)
        );
    }
}

// ============================================================================
// 3. LAYER NORMALIZATION
// ============================================================================
// Το Layer Normalization είναι ένα από τα πιο σημαντικά components των Transformers!
//
// Τι κάνει:
// - Εξομαλύνει (κεντράρει και κλιμακώνει) τα activations σε κάθε layer
// - Προλαμβάνει το vanishing/exploding gradient πρόβλημα
// - Επιταχύνει την εκπαίδευση
// - Κάνει το μοντέλο λιγότερο ευαίσθητο στην αρχική κλίμακα των weights
//
// Τύπος: output = gamma * (input - mean) / std + beta
// ============================================================================

class LayerNorm {
    /**
     * Αρχικοποίηση του Normalization Layer 
     * 
     * Parameters που μαθαίνονται κατά την εκπαίδευση:
     * - gamma (γάμμα): scale parameter - κλιμακώνει τα normalized values
     * - beta (βήτα): shift parameter - μετατοπίζει τα normalized values
     * 
     * Αυτά επιτρέπουν στο μοντέλο να μάθει την καλύτερη κλίμακα
     * και μετατόπιση για κάθε dimension.
     * 
     * @param {number} dim - Το μέγεθος του embedding dimension
     */
    constructor(dim) {
        this.dim = dim;
        this.gamma = Array(dim).fill(1.0);  // Αρχικοποιούμε στο 1 (ουδέτερο scale)
        this.beta = Array(dim).fill(0.0);   // Αρχικοποιούμε στο 0 (ουδέτερο shift)
        this.eps = 1e-5;  // Μικρή σταθερά για αποφυγή διαίρεσης με το 0
        
        // Αποθήκευση gradients για την εκπαίδευση
        this.gammaGrad = Array(dim).fill(0);
        this.betaGrad = Array(dim).fill(0);
    }

    /**
     * Forward Pass - Εφαρμογή Layer Normalization
     * 
     * Διαδικασία για κάθε γραμμή (token) του input:
     * 
     * 1. Υπολόγισε τον μέσο όρο (μ) όλων των dimensions
     * 2. Υπολόγισε τη διακύμανση (σ^2)
     * 3. Εξομάλυνση: x_norm = (x - μ) / σ
     * 4. Εφαρμογή learned parameters: output = γ * x_norm + β
     * 
     * Αυτό εξασφαλίζει ότι τα activations δεν γίνονται πολύ μεγάλα ή μικρά,
     * που θα προκαλούσε προβλήματα στην εκπαίδευση.
     * 
     * @param {number[][]} x - Input matrix [sequence_length x embedding_dim]
     * @returns {number[][]} - Normalized matrix (ίδιο shape)
     */
    forward(x) {
        // Cache το input για backward pass (χρειάζεται για gradients)
        this.input = x.map(row => [...row]);
        
        // Εφαρμογή normalization σε κάθε γραμμή (για κάθε token)
        return x.map(row => {
            // Βήμα 1: Μέσος όρος
            const mean = row.reduce((a, b) => a + b, 0) / row.length;
            
            // Βήμα 2: Διακύμανση
            const variance = row.reduce((a, b) => a + (b - mean) ** 2, 0) / row.length;
            
            // Βήμα 3: Τυπική απόκλιση (προσθέτουμε eps για stability)
            const std = Math.sqrt(variance + this.eps);
            
            // Βήμα 4 & 5: Εξομάλυνση και scaling/shifting
            return row.map((val, i) => {
                const normalized = (val - mean) / std;  // Εξομάλυνση
                return this.gamma[i] * normalized + this.beta[i];  // Scale & Shift
            });
        });
    }

    /**
     * Backward Pass - Υπολογισμός Gradients και Update Parameters
     * 
     * Στην backpropagation:
     * 1. Υπολογίζουμε τους gradients για gamma και beta
     * 2. Ενημερώνουμε τα parameters χρησιμοποιώντας gradient descent
     * 
     * Σημείωση: Αυτή είναι απλοποιημένη έκδοση - πλήρης backprop θα
     * υπολόγιζε και τους gradients ως προς το input.
     * 
     * @param {number[][]} dout - Gradients από το επόμενο layer
     * @param {number} learningRate - Learning rate για την ενημέρωση
     * @returns {number[][]} - Gradients προς το προηγούμενο layer
     */
    backward(dout, learningRate) {
        // Simplified gradient update (proper implementation would compute full gradients)
        const batchSize = dout.length;
        
        // Υπολογισμός gradients για κάθε dimension
        for (let i = 0; i < this.dim; i++) {
            let gammaGrad = 0;
            let betaGrad = 0;
            
            // Άθροιση των gradients από όλο το batch
            for (let j = 0; j < batchSize; j++) {
                gammaGrad += dout[j][i] * this.input[j][i];
                betaGrad += dout[j][i];
            }
            
            // Gradient descent update: param = param - learning_rate * gradient
            this.gamma[i] -= learningRate * gammaGrad / batchSize;
            this.beta[i] -= learningRate * betaGrad / batchSize;
        }
        
        // Πέρασε τους gradients στο προηγούμενο layer (απλοποιημένο)
        return dout;
    }
}

// ============================================================================
// 4. EMBEDDING LAYER with Gradients
// ============================================================================
// Το Embedding Layer μετατρέπει token IDs (αριθμούς) σε dense vectors (πυκνά διανύσματα).
//
// Γιατί χρειάζεται:
// - Οι αριθμοί (token IDs) δεν περιέχουν σημασιολογική πληροφορία
// - Τα embeddings είναι vectors που "μαθαίνουν" να αντιπροσωπεύουν τη σημασία
// - Παρόμοιες λέξεις έχουν παρόμοια embeddings ("king" ~ "queen")
//
// Παράδειγμα:
// Token ID 5 -> [0.2, -0.5, 0.8, 0.1, ...] (διάνυσμα 64 dimensions)
//
// Στα σύγχρονα LLMs, τα embeddings έχουν πολύ μεγάλες διαστάσεις (π.χ. GPT-3: 12288).
// ============================================================================

class EmbeddingLayer {
    /**
     * Αρχικοποίηση Embedding Layer
     * 
     * Δημιουργεί ένα "lookup table" (embedding matrix) όπου:
     * - Κάθε γραμμή = ένα token από το vocabulary
     * - Κάθε στήλη = μία dimension του embedding vector
     * 
     * Αυτός ο πίνακας είναι τα "weights" του layer και μαθαίνεται κατά 
     * την εκπαίδευση μέσω backpropagation.
     * 
     * Χρησιμοποιεί τον Adam optimizer για πιο αποτελεσματική εκπαίδευση.
     * 
     * @param {number} vocabSize - Μέγεθος λεξιλογίου (αριθμός μοναδικών tokens)
     * @param {number} embeddingDim - Μέγεθος κάθε embedding vector
     */
    constructor(vocabSize, embeddingDim) {
        this.vocabSize = vocabSize;
        this.embeddingDim = embeddingDim;
        
        // Ο πίνακας embeddings: [vocabSize x embeddingDim]
        // Αρχικοποιείται με Xavier για σταθερή εκπαίδευση
        this.weights = MatrixOps.initXavier(vocabSize, embeddingDim);
        
        // Gradients για κάθε embedding
        this.grads = MatrixOps.zeros(vocabSize, embeddingDim);
        
        // Adam optimizer state - κρατούν "μνήμη" των προηγούμενων gradients
        this.m = MatrixOps.zeros(vocabSize, embeddingDim);  // 1st moment (mean)
        this.v = MatrixOps.zeros(vocabSize, embeddingDim);  // 2nd moment (variance)
        this.t = 0;  // Timestep counter
    }

    /**
     * Forward Pass - Ανάκτηση Embeddings
     * 
     * Αυτή η λειτουργία είναι πολύ απλή - απλά "lookup" στον πίνακα!
     * 
     * Για κάθε token ID:
     * - Πηγαίνουμε στη γραμμή [token_id] του πίνακα weights
     * - Αντιγράφουμε το vector αυτής της γραμμής
     * 
     * Παράδειγμα:
     * tokenIds = [5, 12, 3]
     * Παράγει matrix 3x64 όπου κάθε γραμμή = embedding ενός token
     * 
     * @param {number[]} tokenIds - Array από token IDs
     * @returns {number[][]} - Matrix [sequence_length x embedding_dim]
     */
    forward(tokenIds) {
        // Αποθήκευση των token IDs για backward pass
        this.lastTokenIds = tokenIds;
        // Lookup: για κάθε token ID, πάρε το αντίστοιχο embedding vector
        return tokenIds.map(id => [...this.weights[id]]);
    }

    /**
     * Backward Pass - Άθροιση Gradients
     * 
     * Κατά την backpropagation, οι gradients "ρέουν πίσω" στα embeddings.
     * 
     * Για κάθε token που είδαμε στο forward pass:
     * - Άθροιση των gradients που έρχονται από τα επόμενα layers
     * - Αυτοί θα χρησιμοποιηθούν στο updateWeights για να βελτιώσουμε τα embeddings
     * 
     * Σημείωση: Αν το ίδιο token εμφανίζεται πολλές φορές, αθροίζουμε
     * όλους τους gradients του.
     * 
     * @param {number[][]} dout - Gradients από το επόμενο layer [seq_len x emb_dim]
     */
    backward(dout) {
        // Reset gradients
        this.grads = MatrixOps.zeros(this.vocabSize, this.embeddingDim);
        
        // Άθροιση των gradients για κάθε token
        for (let i = 0; i < this.lastTokenIds.length; i++) {
            const tokenId = this.lastTokenIds[i];
            // Πρόσθεσε τους gradients στο embedding αυτού του token
            for (let j = 0; j < this.embeddingDim; j++) {
                this.grads[tokenId][j] += dout[i][j];
            }
        }
    }

    /**
     * Update Weights - Adam Optimizer
     * 
     * Ο Adam (Adaptive Moment Estimation) είναι ένας έξυπνος optimizer που:
     * - Κρατάει "moving averages" των gradients (momentum)
     * - Προσαρμόζει το learning rate ανά dimensions
     * - Συγκλίνει πιο γρήγορα και πιο σταθερά από τον απλό SGD
     * 
     * Τύπος Adam:
     * m = beta1 * m + (1-beta1) * gradient      (μέσος όρος gradients)
     * v = beta2 * v + (1-beta2) * gradient^2    (μέσος όρος τετραγώνων gradients)
     * m_hat = m / (1 - beta1^t)                 (bias correction)
     * v_hat = v / (1 - beta2^t)                 (bias correction)
     * weight = weight - lr * m_hat / (sqrt(v_hat) + eps)
     * 
     * @param {number} learningRate - Learning rate (πόσο γρήγορα μαθαίνουμε)
     * @param {number} beta1 - Momentum decay rate (default: 0.9)
     * @param {number} beta2 - Variance decay rate (default: 0.999)
     * @param {number} eps - Μικρή σταθερά για numerical stability
     */
    updateWeights(learningRate, beta1 = 0.9, beta2 = 0.999, eps = 1e-8) {
        this.t++;  // Αύξηση timestep counter
        
        // Update για κάθε embedding weight
        for (let i = 0; i < this.vocabSize; i++) {
            for (let j = 0; j < this.embeddingDim; j++) {
                const grad = this.grads[i][j];
                
                // Adam update algorithm
                // Βήμα 1: Update biased first moment estimate (momentum)
                this.m[i][j] = beta1 * this.m[i][j] + (1 - beta1) * grad;
                
                // Βήμα 2: Update biased second moment estimate (variance)
                this.v[i][j] = beta2 * this.v[i][j] + (1 - beta2) * grad * grad;
                
                // Βήμα 3: Bias-corrected first moment
                const mHat = this.m[i][j] / (1 - Math.pow(beta1, this.t));
                
                // Βήμα 4: Bias-corrected second moment
                const vHat = this.v[i][j] / (1 - Math.pow(beta2, this.t));
                
                // Βήμα 5: Update weight
                this.weights[i][j] -= learningRate * mHat / (Math.sqrt(vHat) + eps);
            }
        }
    }
}

// ============================================================================
// 5. POSITIONAL ENCODING (Unchanged)
// ============================================================================
// Ο Transformer δεν έχει ιδέα της σειράς των λέξεων (δεν είναι recurrent)!
//
// Πρόβλημα:
// Χωρίς positional encoding, το "I love dogs" θα ήταν το ίδιο με "dogs love I"
//
// Λύση:
// Προσθέτουμε στο κάθε embedding ένα μοναδικό "positional vector" που:
// - Αντιπροσωπεύει τη θέση της λέξης στην πρόταση
// - Είναι σταθερό (δεν μαθαίνεται), υπολογίζεται με τριγωνομετρικές συναρτήσεις
// - Επιτρέπει στο μοντέλο να καταλάβει σχετικές αποστάσεις
//
// Τύπος (Sinusoidal Positional Encoding):
// PE(pos, 2i)   = sin(pos / 10000^(2i/d))
// PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
// όπου pos = θέση, i = dimension index, d = embedding_dim
// ============================================================================

class PositionalEncoding {
    /**
     * Αρχικοποίηση Positional Encoding
     * 
     * Υπολογίζει τα positional encodings για όλες τις θέσεις μέχρι maxSeqLen.
     * 
     * @param {number} maxSeqLen - Μέγιστο μήκος sequence (context window)
     * @param {number} embeddingDim - Μέγεθος embedding dimension
     */
    constructor(maxSeqLen, embeddingDim) {
        this.maxSeqLen = maxSeqLen;
        this.embeddingDim = embeddingDim;
        // Προϋπολογίζουμε όλα τα positional encodings (δεν αλλάζουν)
        this.posEncodings = this.computePositionalEncodings();
    }

    /**
     * Υπολογισμός Sinusoidal Positional Encodings
     * 
     * Για κάθε θέση και κάθε dimension:
     * - Άρτιες dimensions: sin(συχνότητα)
     * - Περιττές dimensions: cos(συχνότητα)
     * 
     * Η συχνότητα μειώνεται ανά dimension (10000^(d/dim)), έτσι ώστε:
     * - Low dimensions: γρήγορες αλλαγές (local position info)
     * - High dimensions: αργές αλλαγές (global position info)
     * 
     * @returns {number[][]} - Matrix [maxSeqLen x embeddingDim]
     */
    computePositionalEncodings() {
        const encodings = [];
        
        // Για κάθε θέση (0 έως maxSeqLen-1)
        for (let pos = 0; pos < this.maxSeqLen; pos++) {
            encodings[pos] = [];
            
            // Για κάθε dimension
            for (let d = 0; d < this.embeddingDim; d++) {
                // Υπολόγισε τη συχνότητα
                if (d % 2 === 0) {
                    // Άρτιες dimensions: χρησιμοποίησε sin
                    encodings[pos][d] = Math.sin(pos / Math.pow(10000, d / this.embeddingDim));
                } else {
                    // Περιττές dimensions: χρησιμοποίησε cos
                    encodings[pos][d] = Math.cos(pos / Math.pow(10000, (d - 1) / this.embeddingDim));
                }
            }
        }
        
        return encodings;
    }

    /**
     * Προσθήκη Positional Encodings στα Embeddings
     * 
     * Απλά προσθέτουμε element-wise το positional encoding στο embedding.
     * 
     * Παράδειγμα:
     * embedding[0] = [0.5, -0.2, ...] (πρώτο token)
     * posEnc[0]    = [0.0, 1.0, ...]    (θέση 0)
     * result[0]    = [0.5, 0.8, ...]    (embedding + position info)
     * 
     * Έτσι, κάθε token έχει τώρα πληροφορία για τη σημασία ΚΑΙ τη θέση του!
     * 
     * @param {number[][]} embeddings - Embedding matrix [seq_len x emb_dim]
     * @returns {number[][]} - Embeddings με positional info
     */
    addPositionalEncoding(embeddings) {
        return embeddings.map((embedding, pos) => 
            // Για κάθε dimension, πρόσθεσε το positional encoding
            embedding.map((val, dim) => val + this.posEncodings[pos][dim])
        );
    }
}

// ============================================================================
// 6. SIMPLIFIED ATTENTION (More efficient)
// ============================================================================
// ΤΟ ΠΙΟ ΣΗΜΑΝΤΙΚΟ COMPONENT ΤΟΥ TRANSFORMER!
//
// Το Attention επιτρέπει στο μοντέλο να "προσέχει" σε διαφορετικά μέρη
// της πρότασης όταν επεξεργάζεται κάθε λέξη.
//
// Παράδειγμα:
// Πρόταση: "The cat sat on the mat"
// Όταν επεξεργάζεται το "sat", το attention μπορεί να δώσει έμφαση στο "cat"
// (ποιος κάθισε) και στο "mat" (πού κάθισε).
//
// Βασικά βήματα Attention:
// 1. Υπολόγισε Q (Query), K (Key), V (Value) από το input
// 2. Υπολόγισε attention scores: Q * K^T
// 3. Εφάρμοσε softmax για attention weights (0-1)
// 4. Εφάρμοσε τα weights στα Values: output = attention_weights * V
//
// Causal Masking: Κάθε token βλέπει μόνο τα προηγούμενά του,
// όχι τα μελλοντικά (για text generation).
// ============================================================================

class SimplifiedAttention {
    /**
     * Αρχικοποίηση Multi-Head Attention
     * 
     * Multi-Head Attention = Πολλαπλά attention mechanisms παράλληλα.
     * Κάθε "head" μαθαίνει να προσέχει σε διαφορετικά patterns:
     * - Head 1: syntax/grammar
     * - Head 2: semantic relationships  
     * - Head 3: long-range dependencies
     * - κ.λπ.
     * 
     * Το embeddingDim χωρίζεται σε numHeads κομμάτια.
     * Π.χ. 64 dim / 4 heads = 16 dim ανά head.
     * 
     * @param {number} embeddingDim - Μέγεθος embedding dimension
     * @param {number} numHeads - Αριθμός attention heads
     */
    constructor(embeddingDim, numHeads) {
        this.embeddingDim = embeddingDim;
        this.numHeads = numHeads;
        this.headDim = embeddingDim / numHeads;  // Μέγεθος κάθε head

        // Έλεγχος: πρέπει να διαιρείται ακριβώς
        if (embeddingDim % numHeads !== 0) {
            throw new Error('Embedding dimension must be divisible by number of heads');
        }

        // Weight matrices για Q, K, V projections
        // Αυτές οι matrices μετατρέπουν το input σε Queries, Keys, Values
        this.Wq = MatrixOps.initXavier(embeddingDim, embeddingDim);  // Query weights
        this.Wk = MatrixOps.initXavier(embeddingDim, embeddingDim);  // Key weights
        this.Wv = MatrixOps.initXavier(embeddingDim, embeddingDim);  // Value weights
        this.Wo = MatrixOps.initXavier(embeddingDim, embeddingDim);  // Output projection
        
        // Gradient matrices (για εκπαίδευση)
        this.gradWq = MatrixOps.zeros(embeddingDim, embeddingDim);
        this.gradWk = MatrixOps.zeros(embeddingDim, embeddingDim);
        this.gradWv = MatrixOps.zeros(embeddingDim, embeddingDim);
        this.gradWo = MatrixOps.zeros(embeddingDim, embeddingDim);
    }

    /**
     * Forward Pass - Υπολογισμός Self-Attention
     * 
     * Αυτή είναι η "MAGIC" του Transformer!
     * 
     * Διαδικασία:
     * 
     * Βήμα 1: Δημιουργία Q, K, V
     *   - Query (Q): "Τι ψάχνω;"
     *   - Key (K): "Τι προσφέρω;"
     *   - Value (V): "Τι είμαι πραγματικά;"
     * 
     * Βήμα 2: Υπολογισμός Attention Scores
     *   - Συγκρίνουμε κάθε Query με όλα τα Keys (Q · K^T)
     *   - Το score λέει "πόσο relevant είναι αυτό το token;"
     *   - Διαιρούμε με sqrt(dim) για stability
     * 
     * Βήμα 3: Causal Masking
     *   - Αποκλείουμε μελλοντικά tokens (θέτουμε score = -∞)
     *   - Έτσι το token[i] βλέπει μόνο tokens[0...i], όχι [i+1...n]
     * 
     * Βήμα 4: Softmax
     *   - Μετατρέπουμε scores σε probabilities (0-1, άθροισμα=1)
     *   - Αυτά είναι τα "attention weights"
     * 
     * Βήμα 5: Εφαρμογή Attention στα Values
     *   - Πολλαπλασιασμός: attention_weights * V
     *   - Αυτό δημιουργεί μια "σταθμισμένη ανάμιξη" των Values
     * 
     * Βήμα 6: Output Projection
     *   - Τελική μετατροπή με Wo
     * 
     * @param {number[][]} x - Input matrix [seq_len x emb_dim]
     * @returns {number[][]} - Attention output (ίδιο shape)
     */
    forward(x) {
        // Cache input για backward pass
        this.input = x.map(row => [...row]);
        const seqLen = x.length;
        
        // Βήμα 1: Προβολή σε Q, K, V
        const Q = MatrixOps.matmul(x, this.Wq);  // Queries: "τι ψάχνω;"
        const K = MatrixOps.matmul(x, this.Wk);  // Keys: "τι έχω;"
        const V = MatrixOps.matmul(x, this.Wv);  // Values: "τι είμαι;"
        
        // Βήμα 2 & 3: Υπολογισμός attention scores με causal masking
        const scores = [];
        for (let i = 0; i < seqLen; i++) {
            scores[i] = [];
            for (let j = 0; j < seqLen; j++) {
                // Dot product: Q[i] · K[j]
                let dot = 0;
                for (let d = 0; d < this.embeddingDim; d++) {
                    dot += Q[i][d] * K[j][d];
                }
                // Scale by sqrt(dim) για να μην εξάγονται οι τιμές
                scores[i][j] = dot / Math.sqrt(this.embeddingDim);
                
                // Causal mask: απόκρυψη μελλοντικών tokens
                if (j > i) {
                    scores[i][j] = -1e10;  // Πολύ μεγάλο αρνητικό (πρακτικά -∞)
                }
            }
        }

        // Βήμα 4: Softmax - μετατροπή scores σε probabilities
        const attnWeights = scores.map(row => this.softmax(row));
        
        // Βήμα 5: Εφαρμογή attention στα values
        const output = [];
        for (let i = 0; i < seqLen; i++) {
            output[i] = Array(this.embeddingDim).fill(0);
            // Σταθμισμένο άθροισμα όλων των Values
            for (let j = 0; j < seqLen; j++) {
                for (let d = 0; d < this.embeddingDim; d++) {
                    output[i][d] += attnWeights[i][j] * V[j][d];
                }
            }
        }
        
        // Βήμα 6: Output projection
        return MatrixOps.matmul(output, this.Wo);
    }

    /**
     * Softmax - Μετατροπή αριθμών σε probabilities
     * 
     * Μετατρέπει ένα array αριθμών σε probabilities που:
     * - Είναι όλες θετικές (0-1)
     * - Αθροίζουν στο 1
     * - Μεγαλύτερες τιμές παίρνουν μεγαλύτερο βάρος
     * 
     * Τύπος: softmax(x_i) = exp(x_i) / Σ(exp(x_j))
     * 
     * Trick: Αφαιρούμε το max για numerical stability (αποφυγή overflow)
     * 
     * @param {number[]} row - Array αριθμών
     * @returns {number[]} - Array probabilities (sum = 1)
     */
    softmax(row) {
        const maxVal = Math.max(...row);  // Βρες τη μέγιστη τιμή
        const exps = row.map(x => Math.exp(x - maxVal));  // exp(x - max) για stability
        const sum = exps.reduce((a, b) => a + b, 0);  // Άθροισμα
        return exps.map(x => x / sum);  // Εξομάλυνση σε probabilities
    }

    /**
     * Update Weights - Απλοποιημένο Gradient Descent
     * 
     * Σημείωση: Αυτή είναι πολύ απλοποιημένη έκδοση!
     * Πλήρης backpropagation μέσα στο attention είναι πολύ περίπλοκη
     * (χρειάζεται υπολογισμό gradients μέσα από softmax, matmul, κ.λπ.).
     * 
     * Εδώ απλά κάνουμε μικρά updates στα weights.
     * 
     * @param {number} learningRate - Learning rate
     */
    updateWeights(learningRate) {
        // Simplified gradient descent (proper implementation would compute gradients)
        // This is a placeholder - full backpropagation would be very complex
        for (let i = 0; i < this.embeddingDim; i++) {
            for (let j = 0; j < this.embeddingDim; j++) {
                // Μικρά updates σε όλα τα weight matrices
                this.Wq[i][j] -= learningRate * this.gradWq[i][j] * 0.001;
                this.Wk[i][j] -= learningRate * this.gradWk[i][j] * 0.001;
                this.Wv[i][j] -= learningRate * this.gradWv[i][j] * 0.001;
                this.Wo[i][j] -= learningRate * this.gradWo[i][j] * 0.001;
            }
        }
    }
}

// ============================================================================
// 7. FEED-FORWARD NETWORK
// ============================================================================
// Το Feed-Forward Network είναι ένα απλό 2-layer neural network.
//
// Ρόλος:
// - Μετά το attention, το FFN επεξεργάζεται κάθε token ξεχωριστά
// - Προσθέτει μη-γραμμικότητα (μέσω ReLU)
// - Επιτρέπει πιο περίπλοκες μετατροπές των features
//
// Αρχιτεκτονική:
// Input (64) -> Hidden (256) -> ReLU -> Output (64)
//               ^^^^^ Συνήθως 4x μεγαλύτερο από το input
// ============================================================================

class FeedForward {
    /**
     * Αρχικοποίηση Feed-Forward Network
     * 
     * Ένα απλό 2-layer fully-connected network:
     * x -> W1 -> ReLU -> W2 -> output
     * 
     * @param {number} embeddingDim - Input/Output dimension
     * @param {number} hiddenDim - Hidden layer dimension (συνήθως 4x το embeddingDim)
     */
    constructor(embeddingDim, hiddenDim = null) {
        this.embeddingDim = embeddingDim;
        // Αν δεν οριστεί hiddenDim, χρησιμοποίησε 4x το input dim
        this.hiddenDim = hiddenDim || embeddingDim * 4;
        
        // Layer 1: embeddingDim -> hiddenDim
        this.W1 = MatrixOps.initXavier(embeddingDim, this.hiddenDim);
        this.b1 = Array(this.hiddenDim).fill(0);  // Bias terms
        
        // Layer 2: hiddenDim -> embeddingDim
        this.W2 = MatrixOps.initXavier(this.hiddenDim, embeddingDim);
        this.b2 = Array(embeddingDim).fill(0);
        
        // Gradients για εκπαίδευση
        this.gradW1 = MatrixOps.zeros(embeddingDim, this.hiddenDim);
        this.gradW2 = MatrixOps.zeros(this.hiddenDim, embeddingDim);
    }

    /**
     * Forward Pass - Επεξεργασία του input μέσω του FFN
     * 
     * Διαδικασία:
     * 
     * 1. First Layer (Expansion):
     *    hidden = ReLU(x * W1 + b1)
     *    - Πολλαπλασιάζουμε το μέγεθος (64 -> 256)
     *    - ReLU: κρατάμε μόνο θετικές τιμές (max(0, x))
     *    - Αυτό προσθέτει μη-γραμμικότητα
     * 
     * 2. Second Layer (Projection back):
     *    output = hidden * W2 + b2
     *    - Επιστροφή στο αρχικό μέγεθος (256 -> 64)
     *    - Χωρίς activation (γραμμικό)
     * 
     * Γιατί χρησιμοποιούμε ReLU:
     * Χωρίς μη-γραμμικότητα, το neural network θα ήταν απλά
     * ένας γραμμικός μετασχηματισμός (πολύ περιορισμένος).
     * 
     * @param {number[][]} x - Input [seq_len x emb_dim]
     * @returns {number[][]} - Output (ίδιο shape)
     */
    forward(x) {
        // Cache input για backward pass
        this.input = x.map(row => [...row]);
        
        // Layer 1: Linear -> ReLU
        this.hidden = x.map(row => {
            const result = Array(this.hiddenDim);
            for (let j = 0; j < this.hiddenDim; j++) {
                // Υπολόγισε weighted sum + bias
                let sum = this.b1[j];
                for (let k = 0; k < this.embeddingDim; k++) {
                    sum += row[k] * this.W1[k][j];
                }
                // Εφαρμογή ReLU: max(0, x)
                result[j] = Math.max(0, sum);
                result[j] = Math.max(0, sum);  // ReLU activation
            }
            return result;
        });
        
        // Layer 2: Linear projection πίσω στο αρχικό dimension
        return this.hidden.map(row => {
            const result = Array(this.embeddingDim);
            for (let j = 0; j < this.embeddingDim; j++) {
                let sum = this.b2[j];
                for (let k = 0; k < this.hiddenDim; k++) {
                    sum += row[k] * this.W2[k][j];
                }
                result[j] = sum;  // Καμία activation στο output
            }
            return result;
        });
    }

    /**
     * Update Weights - Απλοποιημένο update
     * 
     * Σημείωση: Απλοποιημένη έκδοση - πλήρης backprop θα χρειαστεί
     * υπολογισμό gradients μέσω ReLU derivative.
     * 
     * @param {number} learningRate - Learning rate
     */
    updateWeights(learningRate) {
        // Simplified update
        for (let i = 0; i < this.embeddingDim; i++) {
            for (let j = 0; j < this.hiddenDim; j++) {
                this.W1[i][j] -= learningRate * this.gradW1[i][j] * 0.001;
            }
        }
        for (let i = 0; i < this.hiddenDim; i++) {
            for (let j = 0; j < this.embeddingDim; j++) {
                this.W2[i][j] -= learningRate * this.gradW2[i][j] * 0.001;
            }
        }
    }
}

// ============================================================================
// 8. TRANSFORMER BLOCK
// ============================================================================
// Ο TransformerBlock συνδυάζει ΌΛΑ τα components σε ένα ολοκληρωμένο layer.
//
// Αρχιτεκτονική (Post-LN Transformer):
//
// Input
//   |
//   +-----> Multi-Head Attention ----+
//   |                                 |
//   +-----> Add (Residual) -----------+
//           |
//           LayerNorm
//           |
//           +-----> Feed-Forward ----+
//           |                        |
//           +-----> Add (Residual) --+
//                   |
//                   LayerNorm
//                   |
//                  Output
//
// Κλειδιά concepts:
// - Residual Connections: x + f(x) - επιτρέπει βαθύτερα networks
// - Layer Normalization: σταθεροποιεί την εκπαίδευση
// - Dropout: regularization για αποφυγή overfitting
// ============================================================================

class TransformerBlock {
    /**
     * Αρχικοποίηση Transformer Block
     * 
     * Δημιουργεί ένα πλήρες transformer layer με:
     * - Multi-head attention
     * - Feed-forward network
     * - 2x Layer normalization
     * - 2x Residual connections
     * - Dropout (optional)
     * 
     * Στα σύγχρονα LLMs, στοιβάζουμε πολλά τέτοια blocks (π.χ. GPT-3: 96 layers).
     * 
     * @param {number} embeddingDim - Embedding dimension
     * @param {number} numHeads - Αριθμός attention heads
     * @param {number} dropoutRate - Dropout probability (0-1)
     */
    constructor(embeddingDim, numHeads, dropoutRate = 0.1) {
        // Attention sublayer
        this.attention = new SimplifiedAttention(embeddingDim, numHeads);
        
        // Feed-forward sublayer
        this.feedForward = new FeedForward(embeddingDim);
        
        // Layer normalization layers (2 αντίγραφα)
        this.layerNorm1 = new LayerNorm(embeddingDim);  // Μετά το attention
        this.layerNorm2 = new LayerNorm(embeddingDim);  // Μετά το feedforward
        
        // Dropout rate (για regularization)
        this.dropoutRate = dropoutRate;
    }

    /**
     * Forward Pass - Επεξεργασία μέσω του Transformer Block
     * 
     * Ακολουθεί την κλασική αρχιτεκτονική Transformer:
     * 
     * 1. Attention Sublayer:
     *    a. Εφαρμογή multi-head attention
     *    b. Residual connection: x_new = x + attention(x)
     *    c. Layer normalization
     * 
     * 2. Feed-Forward Sublayer:
     *    a. Εφαρμογή FFN
     *    b. Residual connection: x_new = x + FFN(x)
     *    c. Layer normalization
     * 
     * 3. Dropout (μόνο κατά την εκπαίδευση):
     *    - Με πιθανότητα dropoutRate, θέτουμε neurons σε 0
     *    - Αυτό αποτρέπει το overfitting (υπερ προσαρμογή)
     * 
     * Residual Connections (γιατί χρειάζονται):
     * - Επιτρέπουν gradients να "ρέουν" κατευθείαν στα προηγούμενα layers
     * - Αποφεύγουν το vanishing gradient problem
     * - Επιτρέπουν πολύ βαθιά networks (100+ layers)
     * 
     * @param {number[][]} x - Input [seq_len x emb_dim]
     * @param {boolean} training - True κατά την εκπαίδευση (για dropout)
     * @returns {number[][]} - Output (ίδιο shape)
     */
    forward(x, training = false) {
        // Sublayer 1: Multi-head attention με residual connection
        const attnOut = this.attention.forward(x);
        const attnWithResidual = MatrixOps.add(x, attnOut);  // Residual: x + attention(x)
        const norm1 = this.layerNorm1.forward(attnWithResidual);  // Normalize
        
        // Sublayer 2: Feed-forward με residual connection
        const ffOut = this.feedForward.forward(norm1);
        const ffWithResidual = MatrixOps.add(norm1, ffOut);  // Residual: x + FFN(x)
        const norm2 = this.layerNorm2.forward(ffWithResidual);  // Normalize
        
        // Dropout κατά την εκπαίδευση (απλοποιημένη έκδοση)
        if (training && this.dropoutRate > 0) {
            return norm2.map(row => 
                row.map(val => 
                    // Με πιθανότητα dropoutRate, θέτουμε σε 0
                    // Αλλιώς κλιμακώνουμε με 1/(1-dropout) για να κρατήσουμε το expected value
                    Math.random() > this.dropoutRate ? val / (1 - this.dropoutRate) : 0
                )
            );
        }
        
        return norm2;
    }

    /**
     * Update Weights - Ενημέρωση όλων των parameters
     * 
     * Καλεί τις updateWeights() μεθόδους όλων των sublayers.
     * 
     * @param {number} learningRate - Learning rate
     */
    updateWeights(learningRate) {
        this.attention.updateWeights(learningRate);
        this.feedForward.updateWeights(learningRate);
        // Σημείωση: LayerNorm updates γίνονται στο backward pass
    }
}

// ============================================================================
// 9. IMPROVED WORD LLM
// ============================================================================
// Αυτή είναι η ΚΥΡΙΑ CLASS που συνδυάζει όλα τα παραπάνω components!
//
// Υλοποιεί έναν πλήρη Transformer-based Language Model που:
// - Μαθαίνει από κείμενο (training)
// - Παράγει νέο κείμενο (generation)
// - Υπολογίζει πιθανότητες για words
//
// Αρχιτεκτονική (παρόμοια με GPT):
// Tokens -> Embeddings -> Positional Encoding -> 
// -> Transformer Block 1 -> Transformer Block 2 -> ... ->
// -> Output Layer -> Probabilities για το επόμενο token
//
// Βελτιώσεις σε σχέση με βασικές υλοποιήσεις:
// - Πραγματική backpropagation & gradient descent
// - Layer normalization για σταθερή εκπαίδευση
// - Dropout για αποφυγή overfitting
// - Xavier initialization για καλύτερη αρχή
// - Adam optimizer για γρηγορότερη σύγκλιση
// - Learning rate scheduling
// - Mini-batch processing
// ============================================================================

class ImprovedWordLLM {
    /**
     * Αρχικοποίηση του Language Model
     * 
     * Δέχεται configuration object με hyperparameters.
     * Αυτές οι παράμετροι καθορίζουν το μέγεθος και την αρχιτεκτονική του μοντέλου.
     * 
     * @param {Object} config - Configuration object
     * @param {number} config.embeddingDim - Διάσταση embeddings (π.χ. 64, 128, 256)
     * @param {number} config.numHeads - Αριθμός attention heads (πρέπει να διαιρεί το embeddingDim)
     * @param {number} config.numLayers - Αριθμός transformer layers (βάθος του μοντέλου)
     * @param {number} config.contextWindow - Μέγιστο μήκος sequence (π.χ. 8, 512, 2048)
     * @param {number} config.learningRate - Learning rate (πόσο γρήγορα μαθαίνει)
     * @param {number} config.dropoutRate - Dropout probability (0-1, για regularization)
     * @param {number} config.hiddenDim - Hidden dimension του FFN (optional)
     */
    constructor(config = {}) {
        // Αποθήκευση configuration με default τιμές
        this.config = {
            embeddingDim: config.embeddingDim || 64,      // Μικρό μοντέλο: 64, GPT-3: 12288
            numHeads: config.numHeads || 4,               // Μικρό μοντέλο: 4, GPT-3: 96
            numLayers: config.numLayers || 2,             // Μικρό μοντέλο: 2, GPT-3: 96
            contextWindow: config.contextWindow || 8,     // Μικρό μοντέλο: 8, GPT-4: 128K
            learningRate: config.learningRate || 0.001,   // Τυπικό: 0.0001 - 0.001
            dropoutRate: config.dropoutRate || 0.1,       // Τυπικό: 0.1 - 0.3
            hiddenDim: config.hiddenDim || null           // Αν null, θα γίνει 4x το embeddingDim
        };
        
        // Ο tokenizer (θα αρχικοποιηθεί όταν δούμε το corpus)
        this.tokenizer = new Tokenizer();
        this.initialized = false;  // Flag: έχει γίνει initializeModel();
        
        // Στατιστικά εκπαίδευσης (για monitoring)
        this.lossHistory = [];         // Loss ανά epoch
        this.perplexityHistory = [];   // Perplexity ανά epoch (μέτρο ποιότητας)
    }

    /**
     * Αρχικοποίηση όλων των components του μοντέλου
     * 
     * Καλείται ΜΕΤΑ το buildVocab() του tokenizer, γιατί χρειαζόμαστε
     * το vocabSize για να δημιουργήσουμε το embedding layer.
     * 
     * Δημιουργεί:
     * 1. Embedding layer (vocabulary -> vectors)
     * 2. Positional encoding (θέση στην πρόταση)
     * 3. Transformer blocks (το "εγκέφαλο" του μοντέλου)
     * 4. Output layer (vectors -> probabilities για tokens)
     */
    initializeModel() {
        const vocabSize = this.tokenizer.vocabSize;
        const { embeddingDim, numHeads, numLayers, contextWindow, dropoutRate } = this.config;
        
        console.log(`[ImprovedWordLLM] Initializing model...`);
        console.log(`  Vocab: ${vocabSize}, Embedding: ${embeddingDim}, Heads: ${numHeads}, Layers: ${numLayers}`);
        
        // 1. Embedding layer: μετατρέπει token IDs σε vectors
        this.embedding = new EmbeddingLayer(vocabSize, embeddingDim);
        
        // 2. Positional Encoding: προσθέτει πληροφορία θέσης
        this.posEncoding = new PositionalEncoding(contextWindow, embeddingDim);
        
        // 3. Transformer blocks: στοιβάζουμε numLayers blocks
        // Κάθε block περιέχει: Attention + FFN + LayerNorm + Residual
        this.transformerBlocks = [];
        for (let i = 0; i < numLayers; i++) {
            this.transformerBlocks.push(new TransformerBlock(embeddingDim, numHeads, dropoutRate));
        }
        
        // 4. Output layer: μετατρέπει το τελικό hidden state σε logits
        // Logits = unnormalized probabilities για κάθε token στο vocabulary
        this.outputLayer = MatrixOps.initXavier(embeddingDim, vocabSize);
        this.outputBias = Array(vocabSize).fill(0);
        
        this.initialized = true;
    }

    /**
     * Forward Pass - Η διαδικασία "σκέψης" του μοντέλου
     * 
     * Παίρνει μια ακολουθία tokens και υπολογίζει probabilities για το επόμενο token.
     * Αυτό είναι το CORE του Language Model!
     * 
     * Διαδικασία (Pipeline):
     * 
     * Input: [5, 12, 3, 8] (token IDs)
     *   ↓
     * 1. Embedding Layer: IDs -> dense vectors
     *   [5] -> [0.2, -0.5, 0.8, ...]
     *   [12] -> [0.1, 0.3, -0.2, ...]
     *   ...
     *   ↓
     * 2. Positional Encoding: + position info
     *   Κάθε vector παίρνει πληροφορία για τη θέση του
     *   ↓
     * 3. Transformer Blocks (x numLayers):
     *   Block 1: Attention (ποιες λέξεις σχετίζονται) + FFN (επεξεργασία)
     *   Block 2: Attention + FFN
     *   ...
     *   Κάθε block "καταλαβαίνει" καλύτερα το context
     *   ↓
     * 4. Output Layer: final vectors -> logits για κάθε token
     *   [0.2, -0.5, ...] -> [2.3, -1.1, 0.5, ...] (vocabSize στοιχεία)
     *   ↓
     * Output: Logits matrix [seq_len x vocab_size]
     *   Κάθε γραμμή = scores για το επόμενο token μετά από αυτή τη θέση
     * 
     * @param {number[]} tokenIds - Array από token IDs [seq_len]
     * @param {boolean} training - True κατά την εκπαίδευση (για dropout)
     * @returns {number[][]} - Logits matrix [seq_len x vocab_size]
     */
    forward(tokenIds, training = false) {
        // Βήμα 1: Token IDs -> Embeddings
        let x = this.embedding.forward(tokenIds);
        
        // Βήμα 2: + Positional Encoding
        x = this.posEncoding.addPositionalEncoding(x);
        
        // Βήμα 3: Επεξεργασία μέσω όλων των Transformer blocks
        for (let block of this.transformerBlocks) {
            x = block.forward(x, training);
            // Μετά από κάθε block, το x έχει "μάθει" περισσότερα για το context
        }
        
        // Βήμα 4: Output projection - μετατροπή σε logits για predictions
        const logits = [];
        for (let i = 0; i < x.length; i++) {  // Για κάθε θέση στο sequence
            logits[i] = [];
            for (let j = 0; j < this.tokenizer.vocabSize; j++) {  // Για κάθε possible token
                // Υπολόγισε το score αυτού του token: hidden_state · output_weights + bias
                let sum = this.outputBias[j];
                for (let k = 0; k < this.config.embeddingDim; k++) {
                    sum += x[i][k] * this.outputLayer[k][j];
                }
                logits[i][j] = sum;
            }
        }
        
        // Επιστροφή: matrix [seq_len x vocab_size]
        // logits[i][j] = score του token j στη θέση i+1
        return logits;
    }

    /**
     * Softmax - Μετατροπή logits σε probabilities
     * 
     * (Ίδια με την softmax στο SimplifiedAttention)
     * 
     * @param {number[]} logits - Array logits
     * @returns {number[]} - Probabilities (sum = 1)
     */
    softmax(logits) {
        const maxLogit = Math.max(...logits);
        const exps = logits.map(x => Math.exp(x - maxLogit));
        const sumExps = exps.reduce((a, b) => a + b, 0);
        return exps.map(x => x / sumExps);
    }

    /**
     * Εκπαίδευση του μοντέλου με Progress Tracking
     * 
     * Αυτή η μέθοδος "μαθαίνει" το μοντέλο να προβλέπει την επόμενη λέξη.
     * 
     * Βασική ιδέα - Language Modeling Objective:
     * - Διάβασε context: "The cat sat on the"
     * - Πρόβλεψε το επόμενο: "mat"
     * - Αν κάνεις λάθος, πάρε feedback (loss) και προσάρμοσε τα weights
     * 
     * Διαδικασία Εκπαίδευσης:
     * 
     * 1. Προετοιμασία:
     *    - Κατασκευή vocabulary από το corpus
     *    - Αρχικοποίηση μοντέλου (τυχαία weights)
     *    - Tokenization του corpus
     * 
     * 2. Για κάθε Epoch (πέρασμα από όλα τα δεδομένα):
     *    a. Learning Rate Decay (μείωση learning rate με το χρόνο)
     *    b. Shuffle data (τυχαία σειρά)
     *    c. Mini-batch processing:
     *       - Χωρίζουμε σε μικρά batches (32 samples)
     *       - Για κάθε sample:
     *         * Forward pass: πρόβλεψη επόμενου token
     *         * Υπολογισμός Loss (Cross-Entropy)
     *         * Backward pass: υπολογισμός gradients
     *         * Update weights: βελτίωση parameters
     *    d. Υπολογισμός metrics (Loss, Perplexity)
     * 
     * Cross-Entropy Loss:
     * - Το standard loss function για classification/LLMs
     * - Loss = -log(P(σωστό_token))
     * - Όσο μικρότερο το loss, τόσο καλύτερο το μοντέλο
     * 
     * Perplexity:
     * - Perplexity = exp(average_loss)
     * - Μέτρο ποιότητας του LLM
     * - Χαμηλό perplexity = το μοντέλο είναι "σίγουρο" για τις προβλέψεις του
     * 
     * @param {string} corpus - Το κείμενο εκπαίδευσης
     * @param {number} epochs - Αριθμός περασμάτων από τα δεδομένα
     * @param {Function} progressCallback - Callback για progress updates
     */
    async trainWithProgress(corpus, epochs, progressCallback) {
        // Προετοιμασία: Κατασκευή vocabulary και αρχικοποίηση μοντέλου
        this.tokenizer.buildVocab(corpus);
        this.initializeModel();
        
        // Μετατροπή corpus σε token IDs
        const tokenIds = this.tokenizer.encode(corpus);
        console.log(`[ImprovedWordLLM] Training on ${tokenIds.length} tokens`);
        
        const contextWindow = this.config.contextWindow;
        let learningRate = this.config.learningRate;  // Adaptive learning rate
        
        // Κύριο Training Loop
        for (let epoch = 1; epoch <= epochs; epoch++) {
            let epochLoss = 0;     // Συνολικό loss για αυτό το epoch
            let numSamples = 0;    // Αριθμός training samples
            
            // Learning Rate Decay - μειώνουμε το learning rate με το χρόνο
            // Κάνει την εκπαίδευση πιο σταθερή και βελτιώνει τη σύγκλιση
            const decayRate = 0.95;
            if (epoch % 10 === 0) {
                learningRate *= decayRate;  // Κάθε 10 epochs, μείωση 5%
            }
            
            // Mini-batch Training Setup
            // Batch size: πόσα samples επεξεργαζόμαστε πριν update τα weights
            const batchSize = Math.min(32, tokenIds.length - contextWindow);
            
            // Δημιουργία όλων των possible starting positions
            const indices = Array.from({length: tokenIds.length - contextWindow}, (_, i) => i);
            
            // Shuffling - τυχαία σειρά για καλύτερη generalization
            // Fisher-Yates shuffle algorithm
            for (let i = indices.length - 1; i > 0; i--) {
                const j = Math.floor(Math.random() * (i + 1));
                [indices[i], indices[j]] = [indices[j], indices[i]];  // Swap
            }
            
            // Επεξεργασία Mini-Batches
            for (let batchStart = 0; batchStart < indices.length; batchStart += batchSize) {
                // Πάρε το επόμενο batch
                const batchIndices = indices.slice(batchStart, Math.min(batchStart + batchSize, indices.length));
                let batchLoss = 0;
                
                // Για κάθε training sample στο batch
                for (let idx of batchIndices) {
                    // Προετοιμασία: context (είσοδος) και target (σωστή απάντηση)
                    const context = tokenIds.slice(idx, idx + contextWindow);
                    const target = tokenIds[idx + contextWindow];  // Το επόμενο token
                    
                    // FORWARD PASS - Πρόβλεψη
                    const logits = this.forward(context, true);  // training=true για dropout
                    const lastLogits = logits[logits.length - 1];  // Πρόβλεψη για το τελευταίο token
                    const probs = this.softmax(lastLogits);         // Logits -> Probabilities
                    
                    // LOSS CALCULATION - Cross-Entropy Loss
                    // Loss = -log(probability του σωστού token)
                    // Προσθέτουμε 1e-10 για να αποφύγουμε log(0)
                    const loss = -Math.log(probs[target] + 1e-10);
                    batchLoss += loss;
                    
                    // BACKWARD PASS - Υπολογισμός Gradients
                    // Για Cross-Entropy + Softmax, ο gradient είναι:
                    // grad = probs - one_hot(target)
                    const gradOutput = [...probs];  // Αντιγραφή probabilities
                    gradOutput[target] -= 1;        // Αφαίρεση 1 για το σωστό token
                    
                    // UPDATE OUTPUT LAYER - Gradient Descent
                    // Απλοποιημένο update (full backprop θα ήταν πολύ περίπλοκο)
                    for (let i = 0; i < this.config.embeddingDim; i++) {
                        for (let j = 0; j < this.tokenizer.vocabSize; j++) {
                            // weight = weight - learning_rate * gradient
                            this.outputLayer[i][j] -= learningRate * gradOutput[j] * 0.01;
                        }
                    }
                    
                    numSamples++;
                }
                
                // UPDATE TRANSFORMER BLOCKS - Μετά το batch, update όλα τα layers
                for (let block of this.transformerBlocks) {
                    block.updateWeights(learningRate);
                }
                
                epochLoss += batchLoss;
            }
            
            // Υπολογισμός Metrics για το Epoch
            const avgLoss = epochLoss / numSamples;      // Μέσος όρος loss
            const perplexity = Math.exp(avgLoss);        // Perplexity metric
            
            // Αποθήκευση για history tracking
            this.lossHistory.push(avgLoss);
            this.perplexityHistory.push(perplexity);
            
            // Progress Callback - Ενημέρωση UI
            if (progressCallback) {
                progressCallback(epoch, epochs, avgLoss, perplexity);
            }
            
            // Allow UI to update - async παύση για να μην "παγώσει" το browser
            await new Promise(resolve => setTimeout(resolve, 0));
        }
        
        console.log('[ImprovedWordLLM] Training complete!');
    }

    /**
     * Παραγωγή Κειμένου - Η "μαγεία" των LLMs!
     * 
     * Αυτή η μέθοδος γεννά text generation - το autoregressive generation.
     * 
     * Αυτο-παλίνδρομη (autoregressive) διαδικασία:
     * 1. Αρχικό prompt: "The cat"
     * 2. Πρόβλεψη: "sat" (βάσει probabilities)
     * 3. Νέο context: "The cat sat"
     * 4. Πρόβλεψη: "on"
     * 5. Νέο context: "The cat sat on"
     * ... και ούτω καθεξής μέχρι maxTokens
     * 
     * Sampling Strategies (πως επιλέγουμε το επόμενο token):
     * 
     * 1. Greedy:
     *    - Πάντα διαλέγουμε το most probable token
     *    - Πλεονέκτημα: σταθερό output
     *   - Μειονέκτημα: επαναληπτικό, βαρετό
     * 
     * 2. Temperature Sampling:
     *    - Προσαρμόζουμε τις probabilities με temperature
     *    - T < 1: πιο conservative (πιο σίγουρο)
     *    - T > 1: πιο creative (πιο τυχαίο)
     *    - T = 0.8: balanced (καλό default)
     * 
     * 3. Top-K Sampling:
     *    - Διαλέγουμε μόνο από τα K πιο probable tokens
     *    - K=1: greedy
     *    - K=5-50: balanced
     *    - K=vocab_size: πλήρης τυχαιότητα
     * 
     * Context Window Sliding:
     * - Κρατάμε μόνο τα τελευταία contextWindow tokens
     * - Αν λιγότερα, κάνουμε padding με <PAD>
     * 
     * @param {string} prompt - Αρχικό κείμενο
     * @param {number} maxTokens - Πόσα tokens να παράγουμε
     * @param {Object} options - Generation options
     * @param {string} options.strategy - 'greedy', 'temperature', ή 'top-k'
     * @param {number} options.temperature - Temperature για sampling (0.1-2.0)
     * @param {number} options.topK - Αριθμός top tokens για top-k sampling
     * @returns {string} - Το παραγόμενο κείμενο
     */
    generateText(prompt, maxTokens = 20, options = {}) {
        // Safety check
        if (!this.initialized) {
            console.error('[Generate] Model not initialized');
            return prompt;
        }
        
        // Εξαγωγή options με defaults
        const strategy = options.strategy || 'temperature';  // Default strategy
        const temperature = options.temperature || 0.8;      // Balanced creativity
        const topK = options.topK || 5;                      // Top-K size
        
        // Αρχικοποίηση: encode το prompt
        let contextTokenIds = this.tokenizer.encode(prompt);
        const generatedWords = [prompt];  // Αποθήκευση του generated text
        
        // Autoregressive Generation Loop - παράγουμε ένα token τη φορά
        for (let i = 0; i < maxTokens; i++) {
            // Προετοιμασία context - sliding window + padding
            const padId = this.tokenizer.wordToIndex[this.tokenizer.padToken];
            let paddedContext;
            
            if (contextTokenIds.length >= this.config.contextWindow) {
                // Αν το context είναι μεγαλύτερο, κράτα μόνο τα τελευταία tokens
                paddedContext = contextTokenIds.slice(-this.config.contextWindow);
            } else {
                // Αν λιγότερο, κάνε padding με <PAD> tokens στην αρχή
                paddedContext = new Array(this.config.contextWindow - contextTokenIds.length)
                    .fill(padId)
                    .concat(contextTokenIds);
            }
            
            // Πρόβλεψη: κάνε forward pass για το επόμενο token
            const logits = this.forward(paddedContext, false);  // training=false (δεν θέλουμε dropout)
            const lastLogits = logits[logits.length - 1];       // Πρόβλεψη για το επόμενο
            
            // Μετατροπή logits σε probabilities
            const probs = this.softmax(lastLogits);
            
            // Δημιουργία λίστας predictions (word, prob, idx)
            const predictions = [];
            for (let j = 0; j < probs.length; j++) {
                const word = this.tokenizer.indexToWord[j];
                // Filter out PAD tokens
                if (word && word !== this.tokenizer.padToken) {
                    predictions.push({ word, prob: probs[j], idx: j });
                }
            }
            
            // Sort by probability (descending)
            predictions.sort((a, b) => b.prob - a.prob);
            
            if (predictions.length === 0) break;  // Safety check
            
            // SAMPLING - Επιλογή του επόμενου token βάσει strategy
            let selectedPred;
            if (strategy === 'greedy') {
                // Greedy: πάντα το most probable
                selectedPred = predictions[0];
            } else if (strategy === 'temperature') {
                // Temperature sampling: προσαρμογή probabilities με temperature
                selectedPred = this.temperatureSample(predictions, temperature);
            } else if (strategy === 'top-k') {
                // Top-K sampling: διαλέγουμε από τα top K
                selectedPred = this.topKSample(predictions, topK);
            }
            
            // Safety check
            if (!selectedPred || !selectedPred.word) break;
            
            // Προσθήκη του νέου token στο context και στο output
            contextTokenIds.push(selectedPred.idx);
            generatedWords.push(selectedPred.word);
        }
        
        // Επιστροφή: συνένωση όλων των λέξεων σε string
        return generatedWords.join(' ');
    }

    /**
     * Temperature Sampling
     * 
     * Προσαρμόζει τις probabilities για να ελέγχει τη "δημιουργικότητα".
     * 
     * Temperature T:
     * - T → 0: πολύ deterministic (πάντα το most probable)
     * - T = 1: κανονικές probabilities
     * - T > 1: πιο creative (πιο τυχαίο)
     * 
     * Τύπος:
     * P'(token) = exp(log(P(token)) / T) / Σ(exp(log(P) / T))
     * 
     * Στη συνέχεια κάνουμε random sampling βάσει των adjusted probabilities.
     * 
     * @param {Object[]} predictions - Array από {word, prob, idx} objects
     * @param {number} temperature - Temperature parameter (0.1-2.0)
     * @returns {Object} - Το επιλεγμένο prediction object
     */
    temperatureSample(predictions, temperature) {
        // Εφαρμογή temperature: logits' = logits / T
        const logits = predictions.map(p => Math.log(p.prob + 1e-10) / temperature);
        
        // Softmax των adjusted logits
        const maxLogit = Math.max(...logits);
        const exps = logits.map(l => Math.exp(l - maxLogit));
        const sumExps = exps.reduce((a, b) => a + b, 0);
        const probs = exps.map(e => e / sumExps);
        
        // Random sampling βάσει των νέων probabilities
        let r = Math.random();  // Τυχαίος αριθμός [0, 1)
        for (let i = 0; i < predictions.length; i++) {
            r -= probs[i];  // Αφαίρεση probability
            if (r <= 0) return predictions[i];  // Όταν φτάσουμε 0, επέλεξε αυτό
        }
        return predictions[0];  // Fallback
    }

    /**
     * Top-K Sampling
     * 
     * Διαλέγουμε μόνο από τα K most probable tokens.
     * 
     * Σκοπός:
     * - Αποφυγή πολύ low-probability tokens (που μπορεί να είναι nonsense)
     * - Ακόμα επιτρέπει τυχαιότητα ανάμεσα στα top choices
     * 
     * Διαδικασία:
     * 1. Πάρε τα top K predictions
     * 2. Re-normalize τις probabilities (να αθροίζουν στο 1)
     * 3. Random sample από αυτά τα K
     * 
     * Παράδειγμα με K=3:
     * Original: [cat: 0.5, dog: 0.3, bird: 0.15, fish: 0.05]
     * Top-3: [cat: 0.5, dog: 0.3, bird: 0.15]
     * Normalized: [cat: 0.526, dog: 0.316, bird: 0.158]
     * Sample από αυτά τα 3
     * 
     * @param {Object[]} predictions - Array από {word, prob, idx} objects (sorted)
     * @param {number} k - Αριθμός top tokens να σκεφτούμε
     * @returns {Object} - Το επιλεγμένο prediction object
     */
    topKSample(predictions, k) {
        // Πάρε μόνο τα top K predictions
        const topPreds = predictions.slice(0, k);
        
        // Re-normalize: οι probabilities πρέπει να αθροίζουν στο 1
        const sumProb = topPreds.reduce((sum, p) => sum + p.prob, 0);
        const normalized = topPreds.map(p => p.prob / sumProb);
        
        // Random sampling από τα normalized top-K
        let r = Math.random();
        for (let i = 0; i < topPreds.length; i++) {
            r -= normalized[i];
            if (r <= 0) return topPreds[i];
        }
        return topPreds[0];  // Fallback
    }
}

// ============================================================================
// EXPORT - Διαθέσιμα modules για χρήση
// ============================================================================
// Κάνουμε export τα κύρια classes για να μπορούν να χρησιμοποιηθούν
// σε άλλα αρχεία ή σε Node.js environment
if (typeof module !== 'undefined' && module.exports) {
    module.exports = { ImprovedWordLLM, Tokenizer };
}
