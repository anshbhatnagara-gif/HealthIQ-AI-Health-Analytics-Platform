from django.urls import path

from . import views

app_name = 'ai_engine'

urlpatterns = [
    path('', views.insights_dashboard, name='dashboard'),
    path('<int:pk>/action/', views.insight_action, name='action'),
    path('api/', views.insights_json, name='api'),
]
