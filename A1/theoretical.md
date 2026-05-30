# Homework 1:Theoretical

### 1. From logits to softmax, and then to NLL loss

##### (1) Calculate the logits of the four candidate words. Write out each element of vector  , and state which word has the largest logit.

$$z = h^TE = 
\begin{bmatrix} 
1 & 2 
\end{bmatrix} 
\begin{bmatrix}
2 & 1 & 0 & -1 \\
1 & 0 & 2 & 1
\end{bmatrix} = 
\begin{bmatrix}
4 & 1 & 4 & 1
\end{bmatrix}$$

The first and third words have the largest logit of 4.

---

##### (2) Calculate the softmax probabilities. You may use the following approximations: $$e^1 \approx 2.72, e^4 \approx 54.60$$ Compute:$$P(cat), P(ball), P(garden), P(banana)$$ and verify that the probabilities sum to approximately 1

We already have logits $z = \begin{bmatrix}4 & 1 & 4 & 1
\end{bmatrix}$

To calculate the softmax probabilities, we first compute the exponentials of the logits:

$$e^z = \begin{bmatrix} e^4 & e^1 & e^4 & e^1 \end{bmatrix} = \begin{bmatrix} 54.60 & 2.72 & 54.60 & 2.72 \end{bmatrix}$$

Next, we normalize these values to obtain the softmax probabilities:

$$P = \frac{e^z}{\sum_{i=1}^4 e^{z_i}} = \frac{1}{114.64} \begin{bmatrix} 54.60 & 2.72 & 54.60 & 2.72 \end{bmatrix} = \begin{bmatrix} 0.476 & 0.024 & 0.476 & 0.024 \end{bmatrix}$$

Thus, the softmax probabilities are:
- $P(cat) \approx 0.476$
- $P(ball) \approx 0.024$
- $P(garden) \approx 0.476$
- $P(banana) \approx 0.024$

$$0.476 + 0.024 + 0.476 + 0.024 = 1.0$$

The probabilities sum to approximately 1.

---

##### (3) Calculate the NLL loss for this sample. Since the true next word is cat, compute: $$L = -\log P(cat)$$ Round your result to three decimal places.

$$L = -\log P(cat) = -\log(0.476) \approx 0.742$$

---

##### (4) Suppose the true next word is changed to garden. Without recomputing the entire softmax, answer the following based on your result above:
- Will the NLL become larger, smaller, or stay the same?
- What does this indicate?

Since the softmax probabilities for "cat" and "garden" are the same (both approximately 0.476), the NLL loss will remain the same.

This indicates that the model is equally confident in predicting both "cat" and "garden" as the next word, which may suggest that the model has not learned to distinguish between these two words effectively in this context.

### 2. Decoding

| Previous Token | Candidate | Probability |
|----------------|-----------|-------------|
| step1: cat     | sat       | 0.5         |
|                | ate       | 0.4         |
|                | on        | 0.1         |
| step2: sat     | on        | 0.6         |
|                | mat       | 0.4         |
| step2: ate     | fish      | 0.9         |
|                | on        | 0.1         |

##### (1) Greedy Search

In greedy search, we select the candidate with the highest probability at each step.

- Step 1: The highest probability is for "sat" (0.5), so we select "sat".
- Step 2: Given "sat", the highest probability is for "on" (0.6), so we select "on".

The generated sequence is: "The cat sat on".

The joint probability of this sequence is:

$$P(\text{The cat sat on}) = P(\text{sat}|\text{The cat}) \times P(\text{on}|\text{The cat sat}) = 0.5 \times 0.6 = 0.3$$

##### (2) Beam Search (k=2)

In beam search with a beam width of 2, we keep track of the top 2 sequences at each step.

- Step 1: The top 2 candidates are "sat" (0.5) and "ate" (0.4). The top 2 sequences: "The cat sat" and "The cat ate", whose probabilities are 0.5 and 0.4, respectively.
- Step 2: For "sat", the candidates are "on" (0.6) and "mat" (0.4). For "ate", the candidates are "fish" (0.9) and "on" (0.1). There are 4 possible sequences: 
    - "The cat sat on" (0.5 * 0.6 = 0.3), 
    - "The cat sat mat" (0.5 * 0.4 = 0.2), 
    - "The cat ate fish" (0.4 * 0.9 = 0.36), 
    - "The cat ate on" (0.4 * 0.1 = 0.04).
    The top 2 sequences are "The cat ate fish" (0.36) and "The cat sat on" (0.3). The final generated sequence is "The cat ate fish" with a joint probability of 0.36.

##### (3) Temperature Sampling

$T = 0.5,P = [0.5,0.4,0.1]$

$P' = \frac{P^{\frac{1}{T}}}{Z} = \frac{[0.5,0.4,0.1]^{2}}{Z} = \frac{[0.25,0.16,0.01]}{0.42} = [0.595,0.381,0.024]$ 

Under new temperature, $P(sat) = 0.595 , P(ate) = 0.381$.

When T decrease, the distribution becomes sharper, which means the model is more likely to select the candidate with the highest original probability (in this case, "sat"). This can lead to more deterministic outputs, but it may also reduce diversity in the generated text.


### 3. Recurrent neural networks

Under given simplicity, $h_t = W_h h_{t-1} + W_x x_t$, and $y_t = W_y h_t$

##### (1) Derive formulae for hidden state $h_2$ and output $y_2$ in terms of the weight matrices $W_y$, $W_h$, $W_x$ and inputs $x_1$, $x_2$.

$$
h_2 = W_h h_1 + W_x x_2 = W_h (W_x x_1) + W_x x_2 
= W_h W_x x_1 + W_x x_2
$$
$$
y_2 = W_y h_2 = W_y (W_h W_x x_1 + W_x x_2) = W_y W_h W_x x_1 + W_y W_x x_2
$$

##### (2) Derive formulae for hidden state $h_3$ and output $y_3$ in terms of the weight matrices $W_y$, $W_h$, $W_x$ and inputs $x_1$, $x_2$, $x_3$.

$$
h_3 = W_h h_2 + W_x x_3 = W_h (W_h W_x x_1 + W_x x_2) + W_x x_3 \\
 = W_h^2 W_x x_1 + W_h W_x x_2 + W_x x_3
$$
$$
y_3 = W_y h_3 = W_y (W_h^2 W_x x_1 + W_h W_x x_2 + W_x x_3) \\ = W_y W_h^2 W_x x_1 + W_y W_h W_x x_2 + W_y W_x x_3
$$


##### (3) Derive formulae for hidden state $h_T$ and output $y_T$ in terms of the weight matrices $W_y$, $W_h$, $W_x$ and inputs $x_1$, $x_2$, $x_3$ ... $x_T$.

$$
h_T = W_h h_{T-1} + W_x x_T \\
= W_h^{T-1} W_x x_1 + W_h^{T-2} W_x x_2 + ... + W_h W_x x_{T-1} + W_x x_T
$$
$$
y_T = W_y h_T \\
= W_y (W_h^{T-1} W_x x_1 + W_h^{T-2} W_x x_2 + ... + W_h W_x x_{T-1} + W_x x_T) \\
 = W_y W_h^{T-1} W_x x_1 + W_y W_h^{T-2} W_x x_2 + ... + W_y W_h W_x x_{T-1} + W_y W_x x_T
$$

##### (4) Suppose the sequence length T is very long. What do you notice about the contribution of the first input $x_1$ to the last output $y_T$ of the RNN?

In the formula of $y_T$, $W_y (W_h^{T-1} W_x x_1)$ represents the contribution of the first input to the last output. As T increases, the term $W_h^{T-1}$ can become very small (if the spectral radius of $W_h$ is less than 1) or very large (if the spectral radius is greater than 1). This means that the influence of the first input $x_1$ on the output $y_T$ can diminish or become unstable as the sequence length increases, making it difficult for the RNN to capture long-term dependencies in the data.

##### (5) Introducing Attention Mechanism

To address the issue identified in question (4), suppose we introduce an **Attention Mechanism** at the output layer. Instead of relying solely on the final hidden state $h^{T}$, the model computes a context vector $c$ as a weighted sum of all hidden states:

$$c = \sum_{i=1}^{T} \alpha_i h_i$$

where $\alpha_i$ are attention weights ($\sum \alpha_i = 1$). The final output is now $y_{attn} = \phi_y(W_y c)$.

**(a) Consider the influence of the first input $x_1$ on the new output $y_{attn}$. Through which specific hidden state does $x_1$ have the most **direct** influence on $y_{attn}$? (Hint: Compare the path from $x_1$ to $y_{attn}$ vs $x_1$ to $y_T$).**

$h_1$ has the most direct influence on $y_{attn}$ because it is included in the context vector $c$ with a weight $\alpha_1$. In contrast, in the original RNN architecture, the influence of $x_1$ on $y_T$ is mediated through multiple hidden states and can diminish over time due to the issues of vanishing gradients. With attention, $x_1$ can directly contribute to the output regardless of the sequence length, as long as $\alpha_1$ is non-zero.

**(b)** Based on your derivation in (4), explain why this Attention architecture helps mitigate the long-term dependency problem when $T$ is very large.

Because the attention mechanism allows the model to directly access all hidden states, it alleviates the information bottleneck in RNN and can effectively capture long-term dependencies. Even if $T$ is very large, the model can still assign a significant attention weight to the relevant hidden state (e.g., $h_1$) that contains information from the first input $x_1$.

---

### 4. Under what conditions is Negative Log-Likelihood equivalent to the Cross-Entropy loss function? Provide the derivation process.

Negative Log-Likelihood (NLL) is equivalent to the Cross-Entropy loss function when the model's output is a probability distribution over classes, and the true labels are represented as one-hot vectors.

**Derivation:**

Let the model output be a probability distribution over \(C\) classes, denoted as \(\hat{y} = [\hat{y}_1, \hat{y}_2, \dots, \hat{y}_C]\), where \(\hat{y}_i = P(y=i|x)\) and \(\sum_{i=1}^C \hat{y}_i = 1\). Let the true label be a one-hot vector \(y = [y_1, y_2, \dots, y_C]\), where \(y_i = 1\) if the true class is \(i\) and 0 otherwise.

The Negative Log-Likelihood (NLL) for a single example is:

\[
\text{NLL} = -\log P(y|x) = -\log \hat{y}_k
\]

where \(k\) is the index of the true class (i.e., \(y_k = 1\)).

The Cross-Entropy loss for a single example is:

\[
\text{Cross-Entropy} = -\sum_{i=1}^C y_i \log \hat{y}_i
\]

Since \(y\) is a one-hot vector, only the term corresponding to the true class \(k\) is non-zero:

\[
\text{Cross-Entropy} = - y_k \log \hat{y}_k = - \log \hat{y}_k
\]

Thus, for one-hot encoded labels, the Cross-Entropy loss is equivalent to the Negative Log-Likelihood.