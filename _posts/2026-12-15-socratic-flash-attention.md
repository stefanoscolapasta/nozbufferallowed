# Socratic flash-attention (Slang)

## NOTE: THIS POST IS WIP (hopefully not forever)

I decided to rebuid my understanding of the attention mechanism by implementing it in Slang, and by trying to beat [FlashAttention-4](https://arxiv.org/abs/2603.05451).<br>
Always giving yourself ambitious goals, it helps keep the challenge interesting and, at least for me, gives me a reason to keep coming back to my side projects.
### Requirements
- [a digitalized version of Socrates](https://github.com/janestreet/agent_skills/blob/master/socratic-tutor/SKILL.md), ready to challenge any doubt and inaccuracy.
- a bunch of time. 

## Zero to hero
For whoever reads this posts: Im a rendering engineer who picked up differentiable rendering and is now into neural rendering.<br>
I feel like a shill talking about anything ML-related; and to be fair, that feeling has never really gone away for many things I "know" or "understand". Because of this and the looming little impostor guy resting on my shoulder, I discovered a not-so-healthy constant necessity to either learn or re-learn and re-study concepts from first principles --> or at least to a deeper abstraction level than what a "oh yeah I guess I get it" would usually accompany.<br><br>
Enough: **Attention**!<br><br>
Im 9 years late talking about [the paper we all know about Im referring to](https://arxiv.org/abs/1706.03762), which introduced the Transformers and Attention.<br>
$$
A = \operatorname{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)
$$
Aaaaand what a beautiful expression, isn't it?<br>
You may absolutely not know what *A*, *Q*, *K* nor *d* are; but I'm pretty sure it makes you think *"wow, there must be something about it".*<br> At least, that's what I thought (I think).<br>
\
Before I try breaking it down, this is how I internalized it:<br><br>
[Need to insert drawing of a fully connected MLP layer VS a global self attention layer]<br>

If you think of a fully connected layer in a traditional MLP-style network, each neuron in layer N-1 is connected with each neuron in layer N, and the connection itself is a weighted linear combination of all elements in the previous layer.<br>
In the context of a transformer-like network, where we have tokens instead of neurons, I like to think each token as a set of neurons. It's a sparser connective tissue compared to a fully connected layer.<br>
But what is attention? What is that expression?<br>
Wx in an MLP becomes A in a global self-attention layer.<br>
Each token can attend to each-other token, but instead of being defined by a simple Weight matrix, its expressed through a set of Q, K and V matrices. These three all stem by projecting the input token space X into them via respective learnt projection matrices. These learnt prjection matrices take the information from the model's D-dimensional embedding space to whatever d-dimensional sub-space was defined for Q/K/V/O (O is just the "output"/"result").<br><br>
[now time to explain the dot product between Q,K.T & talk about how its a similarity score and about how mean and variance are computed for it, how in a dot product like this variance is d and why we need to normalize/scale by sqrt(d) to keep variance at 1 and why Var(S)=1 important to avoid vanishing gradients in the softmax. Explain how division by d would stop learning instead]<br><br>
At this point we are familiar with the motivation and rationale behind this expression, and I hope you'll agree with me on it's elegance (despite, imho, it seeming like an a-posteriori justification for a smart heuristic).<br>

### Naive attention (numpy)

Talk about ex0 and naive numpy attn

### Naive attention (slang)

### Less naive attention using LDS (slang)

### Mid Attention using LDS and online attention (slang)



