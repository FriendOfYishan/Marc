# Marc: Preserving Adaptive Updates with Limited Optimizer State

Kai Hu, Syed Sadaqat Ali Shah, and Hua Huang

[Author preprint](Marc-arxiv.pdf) · [LaTeX source bundle](Marc-arxiv-source.zip) · [Optimizer](../marc/) · [Experimental results](../reproduce/)

Unpack the source bundle and run these commands in the directory containing `main.tex`.

~~~sh
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
~~~

The bundle includes vector figures and the compiled bibliography.
