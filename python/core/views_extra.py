from django.shortcuts import render, redirect
from core.models import Student, Score
from django.db.models import Sum
from django.http import JsonResponse
from core.models import Student, Score, Quiz
from django.contrib.auth.decorators import login_required

def leaderboard(request):
    # Top 5 students by XP
    top_students = Student.objects.order_by('-xp')[:5]
    return render(request, 'core/leaderboard.html', {'top_students': top_students})

# Helper for badges
BADGES = [
    {'name': 'Perfect Attendance', 'desc': '100% attendance!', 'icon': '🏅'},
    {'name': 'Quiz Master', 'desc': 'Score 10/10 in any quiz', 'icon': '🎓'},
    {'name': 'XP Streak', 'desc': 'Earn XP 5 days in a row', 'icon': '🔥'},
]

def badges(request):
    student = Student.objects.get(user=request.user)
    earned = []
    if student.attendance_percentage == 100:
        earned.append(BADGES[0])
    if Score.objects.filter(student=student, score_achieved=10).exists():
        earned.append(BADGES[1])
    # XP streak logic placeholder
    # earned.append(BADGES[2]) if streak detected
    return render(request, 'core/badges.html', {'badges': earned})

# Progress graph (simple XP history)
def progress_graph(request):
    student = Student.objects.get(user=request.user)
    scores = Score.objects.filter(student=student).order_by('submission_date')
    xp_history = [s.xp_awarded for s in scores]
    return render(request, 'core/progress_graph.html', {'xp_history': xp_history})

def feedback(request):
    student = Student.objects.get(user=request.user)
    # Placeholder: teacher feedback logic
    feedbacks = ['Great job on Array quiz!', 'Keep up the attendance!']
    return render(request, 'core/feedback.html', {'feedbacks': feedbacks})

def attendance_streak(request):
    student = Student.objects.get(user=request.user)
    # Placeholder: streak logic
    streak = 5  # Example value
    return render(request, 'core/attendance_streak.html', {'streak': streak})

def motivational_quote(request):
    quotes = [
        'Success is the sum of small efforts repeated day in and day out.',
        'The expert in anything was once a beginner.',
        'Learning never exhausts the mind.',
    ]
    import random
    quote = random.choice(quotes)
    return render(request, 'core/motivational_quote.html', {'quote': quote})

@login_required
def leaderboard_data(request):
    students = Student.objects.all()
    names = [s.user.username for s in students]
    scores = []
    for s in students:
        total = sum(score.score_achieved for score in s.score_set.all())
        scores.append(total)
    return JsonResponse({'students': names, 'scores': scores})

@login_required
def student_score_progress(request):
    student = Student.objects.get(user=request.user)
    scores = Score.objects.filter(student=student).order_by('quiz__id')
    quizzes = [score.quiz.subtopic.name for score in scores]
    score_vals = [score.score_achieved for score in scores]
    return JsonResponse({'quizzes': quizzes, 'scores': score_vals})

@login_required
def teacher_notes(request):
    students = Student.objects.all()
    if request.method == 'POST':
        student_id = request.POST.get('student_id')
        note = request.POST.get('note')
        student = Student.objects.get(id=student_id)
        student.note = note
        student.save()
        return redirect('teacher_notes')
    return render(request, 'core/teacher_notes.html', {'students': students})

@login_required
def quizzes(request):
    quizzes = Quiz.objects.all()
    return render(request, 'core/quizzes.html', {'quizzes': quizzes})

@login_required
def performance(request):
    student = Student.objects.get(user=request.user)
    scores = Score.objects.filter(student=student)
    return render(request, 'core/performance.html', {'scores': scores})
