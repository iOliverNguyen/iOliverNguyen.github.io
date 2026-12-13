// challenges.js: the 🎯 challenge under each demo, checked live from the demo's own state (see challenge.js).
(() => {
  CH.register({
    id: 'beat-greedy', demo: '#play', kind: 'live', topic: 'play',
    goal: 'Beat the <b>greedy</b> player.',
    hint: 'Near the end, count the chains. Can you make it open the long one first?',
    test: s => (s.opp !== 'greedy' ? null : s.margin > 0 ? { ok: true, text: `you won by ${s.margin}.` } : `lost by ${-s.margin}: it's harder than it looks`),
  });
  CH.register({
    id: 'puzzles', demo: '#trap', kind: 'live', topic: 'trap',
    goal: 'Win all three puzzles.',
    hint: 'In each one, the winning line takes fewer boxes than it could.',
    test: s => (s.solved.length === 3 ? { ok: true, text: 'three times, giving boxes away won the game.' } : s.solved.length ? `${s.solved.length} of 3 won` : null),
  });
  CH.register({
    id: 'find-trap', demo: '#oracle', kind: 'live', topic: 'oracle',
    goal: 'After solving, play both sides until you reach a position where <b>taking a box is a mistake</b>.',
    hint: 'Draw lines so that boxes join into corridors, then give one end a third side.',
    test: s => (s.sacrifice ? { ok: true, text: 'there it is: the red lines don\'t take a box.' } : null),
  });
  CH.register({
    id: 'first-no', demo: '#train', kind: 'live', topic: 'train',
    goal: 'Train the table until it makes its <b>first sacrifice</b>, then look at the replay.',
    test: s => (s.first ? { ok: true, text: `game ${nfmt(s.first.game)}.` } : null),
  });
  CH.register({
    id: 'strong', demo: '#train', kind: 'live', topic: 'train',
    goal: 'Keep training until it beats the greedy player in <b>90%</b> of test games.',
    hint: 'This takes a few million games. Does a bigger ε (more exploring) get there faster, or slower?',
    test: s => (s.last && s.last.wins >= 0.9 ? { ok: true, text: `${pct(s.last.wins)} after ${nfmt(s.games)} games.` } : null),
  });
  CH.register({
    id: 'beat-perfect', demo: '#arena', kind: 'live', topic: 'arena',
    goal: 'Beat the <b>perfect</b> player on 3×3.',
    hint: 'It can only lose when it moves first. Go second, and use the values.',
    test: s => (s.size === 3 && s.opp === 'perfect' ? (s.margin > 0 ? { ok: true, text: `you won by ${s.margin}: it never had a chance moving first.` } : 'it won that one. Are you going second?') : null),
  });
  CH.register({
    id: 'beat-search', demo: '#arena', kind: 'live', topic: 'arena',
    goal: 'Beat the <b>search</b> player on 4×4.',
    hint: 'It counts perfectly once no safe line is left. Before that it only follows a rule: who will have to open the first long chain?',
    test: s => (s.size === 4 && s.opp === 'search' ? (s.margin > 0 ? { ok: true, text: `you won by ${s.margin}.` } : `lost by ${-s.margin}`) : null),
  });
})();
