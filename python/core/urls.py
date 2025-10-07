from django.urls import path
from . import views
from . import views_extra
from django.views.generic.base import RedirectView

urlpatterns = [
    path('', RedirectView.as_view(url='login/', permanent=False), name='index'),
    path('signup/', views.signup, name='signup'),
    path('login/', views.login_view, name='login'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('quizzes/', views_extra.quizzes, name='quizzes'),
    path('performance/', views_extra.performance, name='performance'),
    path('flashcards/', views.flashcard_generator, name='flashcards'),
    path('notes/', views.notes_page, name='notes'),
    path('stats/', views.stats_page, name='stats'),
    # Creative features
    path('leaderboard/', views_extra.leaderboard, name='leaderboard'),
    path('badges/', views_extra.badges, name='badges'),
    path('progress_graph/', views_extra.progress_graph, name='progress_graph'),
    path('feedback/', views_extra.feedback, name='feedback'),
    path('attendance_streak/', views_extra.attendance_streak, name='attendance_streak'),
    path('motivational_quote/', views_extra.motivational_quote, name='motivational_quote'),
    # API endpoints for dashboard graphs
    path('leaderboard_data/', views_extra.leaderboard_data, name='leaderboard_data'),
    path('student_score_progress/', views_extra.student_score_progress, name='student_score_progress'),
    path('teacher_notes/', views_extra.teacher_notes, name='teacher_notes'),
    path('generated/<str:fname>/', views.generated_download, name='generated_download'),
    path('flashcards_test_json/', views.flashcards_test_json, name='flashcards_test_json'),
    path('download_anki_csv/', views.download_anki_csv, name='download_anki_csv'),
]
