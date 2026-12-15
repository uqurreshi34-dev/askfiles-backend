from django.urls import path
from .views import ask_ai, health
from .jarvis_api import jarvis_organise
from .plan import ask_ai_plan

urlpatterns = [
    path('ask-ai/', ask_ai),
    path('ask-ai/plan/', ask_ai_plan),
    path('health/', health),
    path('jarvis/organise/', jarvis_organise),
]
