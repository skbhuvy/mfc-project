from django.shortcuts import render, redirect
from django.contrib.auth import login, authenticate
from django.contrib.auth.forms import UserCreationForm, AuthenticationForm
from .models import Student
import requests
from bs4 import BeautifulSoup
from django.http import HttpResponse

def signup(request):
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            Student.objects.create(user=user)
            login(request, user)
            return redirect('dashboard')
    else:
        form = UserCreationForm()
    return render(request, 'core/signup.html', {'form': form})

def login_view(request):
    if request.method == 'POST':
        form = AuthenticationForm(data=request.POST)
        if form.is_valid():
            user = form.get_user()
            login(request, user)
            return redirect('dashboard')
    else:
        form = AuthenticationForm()
    return render(request, 'core/login.html', {'form': form})

def dashboard(request):
    student = Student.objects.get(user=request.user)
    return render(request, 'core/dashboard.html', {'student': student})

def blank_page(request):
    student = Student.objects.get(user=request.user)
    return render(request, 'core/blank.html', {'student': student})

def flashcard_generator(request):
    # Simplified flashcards page: show all Anki cards from learnquest/anki_cards.csv
    from django.conf import settings
    import os, csv

    csv_path = os.path.join(settings.BASE_DIR, 'learnquest', 'anki_cards.csv')
    cards = []
    if os.path.exists(csv_path):
        try:
            with open(csv_path, newline='', encoding='utf-8') as f:
                reader = csv.reader(f)
                rows = list(reader)
                # if header row exists like 'Front,Back' skip it
                if rows and any(h.lower() in ('front', 'back') for h in map(str.lower, rows[0])):
                    rows = rows[1:]
                for r in rows:
                    if not r:
                        continue
                    if len(r) >= 2:
                        cards.append({'question': r[0].strip(), 'answer': r[1].strip()})
                    else:
                        cards.append({'question': r[0].strip(), 'answer': ''})
        except Exception:
            # ignore read errors and show empty list
            cards = []

    student = Student.objects.get(user=request.user)
    return render(request, 'core/flashcards.html', {'student': student, 'cards': cards})


def download_anki_csv(request):
    """Serve the learnquest/anki_cards.csv file as an attachment."""
    from django.conf import settings
    from django.http import FileResponse, Http404
    import os

    csv_path = os.path.join(settings.BASE_DIR, 'learnquest', 'anki_cards.csv')
    if not os.path.exists(csv_path):
        raise Http404('anki_cards.csv not found')
    return FileResponse(open(csv_path, 'rb'), as_attachment=True, filename='anki_cards.csv')


def generated_download(request, fname):
    """Serve generated files from the data directory safely."""
    from django.conf import settings
    from django.http import FileResponse, Http404
    import os
    safe_prefix = os.path.join(settings.BASE_DIR, 'data')
    requested = os.path.normpath(os.path.join(safe_prefix, fname))
    if not requested.startswith(os.path.normpath(safe_prefix)) or not os.path.exists(requested):
        raise Http404("File not found")
    return FileResponse(open(requested, 'rb'), as_attachment=True, filename=fname)


def simple_question_generation(source_text: str, max_cards=10):
    """Very small heuristic-based Q/A generator used as a fallback when model/script fails.

    It finds definition-like sentences and turns them into 'What is X?' questions and
    extracts short answers. This is not as good as an LLM but much better than a fixed template.
    """
    import re
    if not source_text:
        return "Q: What is this topic?\nA: No sufficient text found to generate flashcards.\n"

    # split into sentences
    sentences = re.split(r'(?<=[.?!])\s+', source_text)
    cards = []
    for s in sentences:
        s = s.strip()
        if len(cards) >= max_cards:
            break
        # look for simple definition patterns: "X is ..." or "X are ..."
        m = re.match(r'^(?P<head>[^.\n,]{2,100}?)\s+(is|are|refers to|represents|provides)\s+(?P<rest>.+)', s, re.I)
        if m:
            head = m.group('head')
            rest = m.group('rest')
            q = f"What is {head.strip()}?"
            a = rest.rstrip('.').strip()
            cards.append(f"Q: {q}\nA: {a}\n")

    # fallback: generic split of first N sentences into Q/A pairs
    if not cards:
        for s in sentences[:max_cards]:
            if len(s) < 20:
                continue
            q = s.split('.')[0].strip()
            a = s.strip()
            cards.append(f"Q: What is described by the following statement: {q}?\nA: {a}\n")

    return "\n".join(cards)


def improved_question_generation(source_text: str, max_cards=12):
    """Improved heuristic generator:
    - extract definition sentences (X is/are ...)
    - extract noun phrases (simple heuristics) and make cloze deletions
    - fall back to sentence-based Q/A
    """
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
        # find candidate terms (capitalized phrases and those in parentheses)
        candidates = re.findall(r"\b([A-Z][A-Za-z0-9_\-]{2,40}(?:\s+[A-Z][A-Za-z0-9_\-]{2,40})*)\b", text)
        seen = set()
        for term in candidates:
            if len(cards) >= max_cards:
                break
            t = term.strip()
            if t.lower() in seen or len(t) < 3:
                continue
            seen.add(t.lower())
            # build cloze from first sentence containing the term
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


from django.http import JsonResponse


def flashcards_test_json(request):
    """Quick endpoint to return generated cards as JSON for a sample topic (for testing)."""
    sample_text = (
        "A binary search tree (BST) is a node-based binary tree data structure which has the following properties: "
        "the left subtree of a node contains only nodes with keys less than the node's key, and the right subtree only nodes with keys greater than the node's key. "
        "Inorder traversal produces a sorted sequence. Insert and delete operations have time complexity proportional to the tree height."
    )
    cards = improved_question_generation(sample_text, max_cards=8)
    return JsonResponse({'cards': cards})

from .models import Student, SWOT

def stats_page(request):
    student = Student.objects.get(user=request.user)
    return render(request, 'core/stats.html', {'student': student})

def notes_page(request):
    student = Student.objects.get(user=request.user)
    swot, created = SWOT.objects.get_or_create(student=student)

    if request.method == 'POST':
        swot.strengths = request.POST.get('strengths')
        swot.weaknesses = request.POST.get('weaknesses')
        swot.opportunities = request.POST.get('opportunities')
        swot.threats = request.POST.get('threats')
        swot.save()
        return redirect('notes')

    student = Student.objects.get(user=request.user)
    return render(request, 'core/notes.html', {'swot': swot, 'student': student})
