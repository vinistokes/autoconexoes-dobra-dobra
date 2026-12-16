# Autoconexões de uma singularidade dobra-dobra em Sistemas de Filippov

Material complementar da dissertação de mestrado de **Vinícius Augusto Pereira dos Santos**, orientada pelo Prof. Dr. Otávio Marçal Leandro Gomide (Programa de Pós-Graduação em Matemática, IME/UFG, 2027).

Este repositório reúne os códigos que geram os retratos de fase numéricos do Capítulo 4 e duas animações interativas dos diagramas de bifurcação do Capítulo 3.

## Animações

As animações são páginas HTML autocontidas: basta abri-las em um navegador, sem instalar nada. Em cada uma é possível mover o ponto (α, β) no plano de parâmetros, pedir que ele percorra o plano automaticamente parando sobre cada curva de bifurcação, e acompanhar o retrato de fase local e a lista do que acontece naquele ponto.

| Arquivo | Conteúdo |
| --- | --- |
| [`animacoes/desdobramento_VVA.html`](animacoes/desdobramento_VVA.html) | Caso visível-visível do tipo A (Seção 3.1) |
| [`animacoes/desdobramento_VI.html`](animacoes/desdobramento_VI.html) | Caso visível-invisível (Seção 3.2) |

As páginas também podem ser abertas diretamente em <https://vinistokes.github.io/autoconexoes-dobra-dobra/>.

As duas animações mostram o **caso geral**, e não um exemplo particular: o retrato é construído a partir da forma da função de deslocamento obtida no Capítulo 3,

- caso VV-A: Δ(x) = β + ℓx² − k(x − α)², com o pseudo-equilíbrio em θα;
- caso VI: Δ(x) = β + ℓ(2α − x)² − kx², com a involução ρ<sub>Y</sub>(x) = 2α − x;

com constantes fixas ℓ = −1 e k = −2 (de modo que L = ℓ − k = 1 > 0) e, no caso VV-A, θ = 0,45. Nesse modelo as cinco curvas de bifurcação coincidem com os termos principais das expansões dos teoremas, e as posições sobre Σ são comprimidas para caber na tela, de modo que o retrato é esquemático. As cores seguem as figuras da dissertação: Σ-policiclos críticos em vermelho, γ<sub>1</sub> em verde, γ<sub>2</sub> em violeta, γ<sub>3</sub> em laranja e ciclos ou conexões com deslize em azul. O segmento entre as dobras aparece em ciano quando é a região deslizante Σ<sup>s</sup> e em rosa quando é a região de escape Σ<sup>e</sup>.

A pasta `animacoes/fonte` contém o código das animações; `python3 gen.py vva vi` gera de novo os dois arquivos HTML a partir dele.

## Retratos de fase do Capítulo 4

| Pasta | Exemplo | Saída |
| --- | --- | --- |
| `codigos/exemplo_4_1` | Exemplo 4.1, caso VV-A, família Hamiltoniana | `fig41/` (PDFs dos retratos e arquivos `.tex` das figuras) |
| `codigos/exemplo_4_2_1` | Seção 4.2.1, caso VI em três zonas | `figvi421/` |
| `codigos/exemplo_4_2_2` | Seção 4.2.2, caso VI em duas zonas, sistema polar | `figvi422/` |

Para rodar, com Python 3:

```bash
pip install -r codigos/requirements.txt
cd codigos/exemplo_4_2_1
python retratos_exemplo421.py
```

Os scripts dos exemplos da Seção 4.2 conferem, antes de desenhar, que cada retrato está na região ou curva esperada do diagrama. O script do Exemplo 4.1 também roda no Google Colab, onde baixa automaticamente um `.zip` com as figuras.

## Uso de ferramentas de inteligência artificial

Parte destes códigos foi escrita com o auxílio de ferramentas de inteligência artificial generativa (Claude Opus 5.5, da Anthropic, e Gemini 4 Neon, do Google), como descrito na Declaração do Uso de Inteligência Artificial da dissertação. Todos os resultados foram conferidos pelo autor.
