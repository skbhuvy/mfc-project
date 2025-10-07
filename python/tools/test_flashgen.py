import json
import re

def improved_question_generation(source_text: str, max_cards=12):
    import re
    if not source_text:
        return []
    # normalize
    text = re.sub(r"\s+", " ", source_text)
    sentences = re.split(r'(?<=[.?!])\s+', text)
    cards = []

    # 1) definitions
    for s in sentences:
        if len(cards) >= max_cards:
            break
        m = re.match(r'^(?P<head>[^.\n,]{2,120}?)\s+(is|are|refers to|represents|provides|consists of)\s+(?P<rest>.+)', s, re.I)
        if m:
            head = m.group('head').strip()
            rest = m.group('rest').strip().rstrip('.')
            q = f"What is {head}?"
            a = rest
            cards.append({'question': q, 'answer': a})

    # 2) cloze from short noun phrases (simple: capitalized or bracketed terms)
    if len(cards) < max_cards:
        candidates = re.findall(r"\b([A-Z][A-Za-z0-9_\-]{2,40}(?:\s+[A-Z][A-Za-z0-9_\-]{2,40})*)\b", text)
        seen = set()
        for term in candidates:
            if len(cards) >= max_cards:
                break
            t = term.strip()
            if t.lower() in seen or len(t) < 3:
                continue
            seen.add(t.lower())
            for s in sentences:
                if t in s:
                    cloze_q = s.replace(t, '_____')
                    cards.append({'question': f'Fill the blank: {cloze_q}', 'answer': t})
                    break

    # 3) fallback: convert some sentences to Q/A
    if len(cards) < max_cards:
        for s in sentences:
            if len(cards) >= max_cards:
                break
            if len(s) < 40:
                continue
            q = f"What does the following statement describe: {s.split('.')[0].strip()}?"
            a = s.strip().rstrip('.')
            cards.append({'question': q, 'answer': a})

    # deduplicate
    out = []
    seen_q = set()
    for c in cards:
        key = (c['question'][:120], c['answer'][:120])
        if key in seen_q:
            continue
        seen_q.add(key)
        out.append(c)
    return out

if __name__ == '__main__':
    sample_text = (
        "A binary search tree (BST) is a node-based binary tree data structure which has the following properties: "
        "the left subtree of a node contains only nodes with keys less than the node's key, and the right subtree only nodes with keys greater than the node's key. "
        "Inorder traversal produces a sorted sequence. Insert and delete operations have time complexity proportional to the tree height."
    )
    cards = improved_question_generation(sample_text, max_cards=8)
    print(json.dumps({'cards': cards}, indent=2))
