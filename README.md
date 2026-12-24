understanding the 4th dimensionfrom an intutive perspective (maybe?)
I extracted the difference in neural activations between two positions separated exclusively along the fourth dimension.
\[
v_w=\mathbb E[h(x,y,z,w+\delta)-h(x,y,z,w)]
\]
Then, without physically moving the simulated hand, I injected that activation vector into the network.
\[
h'=h+v_w
\]
Essentially, I artificially induced the internal activation pattern associated with displacement along the fourth dimension.
