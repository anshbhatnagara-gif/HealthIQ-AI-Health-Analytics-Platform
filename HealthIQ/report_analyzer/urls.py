from django.urls import path

from . import views


app_name = 'report_analyzer'

urlpatterns = [
    path('upload/', views.report_upload, name='upload'),
    path('list/', views.report_list, name='list'),
    path('detail/<int:pk>/', views.report_detail, name='detail'),
    path('review/<int:pk>/', views.report_review, name='review'),
    path('review-results/<int:pk>/', views.report_review_results, name='review_results'),
    path('download/<int:pk>/', views.report_download, name='download'),
    path('delete/<int:pk>/', views.report_delete, name='delete'),
]
