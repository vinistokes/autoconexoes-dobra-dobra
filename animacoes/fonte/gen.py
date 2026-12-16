import sys
from pathlib import Path
D = Path(__file__).parent
tpl = (D / 'template.html').read_text()
fonts = (D / 'fonts.css').read_text()
core = (D / 'core.js').read_text()

LEG = {
    'vva': [('--crit', 'Σ-policiclo (Γ<sub>0</sub> e críticos)'), ('--g1', 'γ<sub>1</sub> estável'), ('--g2', 'γ<sub>2</sub> instável'),
            ('--g3', 'γ<sub>3</sub> semiestável'), ('--sl', 'ciclos e conexões com deslize ou escape'),
            ('--ss', 'região deslizante Σ<sup>s</sup>'), ('--se', 'região de escape Σ<sup>e</sup>')],
    'vi': [('--crit', 'Γ<sub>0</sub> e ciclo limite em Σ<sup>+</sup>'), ('--g1', 'γ<sub>1</sub> estável'),
           ('--g2', 'γ<sub>2</sub> instável, ciclo de escape e policiclo de β<sub>2</sub>'), ('--g3', 'γ<sub>3</sub> semiestável'),
           ('--sl', 'ciclo deslizante e policiclo de β<sub>3</sub>'),
           ('--ss', 'região deslizante Σ<sup>s</sup>'), ('--se', 'região de escape Σ<sup>e</sup>')],
}
CFG = {
    'vva': dict(title='Autoconexão dobra-dobra VV-A: desdobramento',
                h1='Autoconexão de uma dobra-dobra visível-visível (VV-A)',
                sub='Desdobramento do Σ-policiclo estável (<i>L</i><sub>0</sub> &gt; 0) em uma família genérica a dois parâmetros'),
    'vi': dict(title='Autoconexão dobra-dobra VI: desdobramento',
               h1='Autoconexão de uma dobra-dobra visível-invisível (VI)',
               sub='Desdobramento do Σ-policiclo estável (<i>L</i><sub>0</sub> &gt; 0) em uma família genérica a dois parâmetros'),
}
FOOT = ('Vinícius A. P. dos Santos, <i>Autoconexões de uma singularidade dobra-dobra em Sistemas de Filippov</i>, '
        'dissertação de mestrado, IME/UFG, 2027. Retrato esquemático do caso geral (Capítulo 3).')
for key in sys.argv[1:]:
    c = CFG[key]
    leg = ''.join(f'<span style="--c:var({v})">{t}</span>' for v, t in LEG[key])
    html = (tpl.replace('{{TITLE}}', c['title']).replace('{{H1}}', c['h1']).replace('{{SUB}}', c['sub'])
            .replace('{{LEGEND}}', leg).replace('{{FOOTER}}', FOOT).replace('{{FONTS}}', fonts)
            .replace('{{MODEL}}', (D / f'model_{key}.js').read_text()).replace('{{CORE}}', core))
    out = D / f'desdobramento_{key.upper()}.html'
    out.write_text(html)
    print(out, len(html))
