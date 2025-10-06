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
    if request.method == 'POST':
        url = request.POST.get('url')
        try:
            response = requests.get(url)
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract text from the webpage
            text = ' '.join(p.get_text() for p in soup.find_all('p'))
            
            # Create a text file as a response
            response = HttpResponse(text, content_type='text/plain')
            response['Content-Disposition'] = f'attachment; filename="notes_from_{url.split("//")[-1].split("/")[0]}.txt"'
            return response
        except requests.exceptions.RequestException as e:
            return render(request, 'core/flashcards.html', {'error': str(e)})
            
    student = Student.objects.get(user=request.user)
    return render(request, 'core/flashcards.html', {'student': student})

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
