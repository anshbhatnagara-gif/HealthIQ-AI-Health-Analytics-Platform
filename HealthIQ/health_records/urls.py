from django.urls import path

from . import views


app_name = 'health_records'

urlpatterns = [
    path('', views.health_record_list, name='list'),
    path('add/', views.health_record_create, name='create'),
    path('<int:pk>/', views.health_record_detail, name='detail'),
    path('<int:pk>/edit/', views.health_record_update, name='update'),
    path('<int:pk>/delete/', views.health_record_delete, name='delete'),
]
