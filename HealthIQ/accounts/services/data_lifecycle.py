from django.contrib.auth import get_user_model
from django.core.exceptions import ObjectDoesNotExist
from django.core.serializers.json import DjangoJSONEncoder
from django.db import transaction
from django.http import JsonResponse
from django.utils import timezone

from health_profiles.models import HealthProfile
from health_records.models import HealthRecord
from ml_engine.storage import UnsafeModelStoragePath, delete_owner_model_storage
from report_analyzer.models import HealthReport
from report_analyzer.storage import (
    UnsafeStoragePath,
    delete_storage_file,
    resolve_storage_path,
)


class DataDeletionError(Exception):
    pass


def build_personal_data_export(user):
    profile = HealthProfile.objects.filter(user_id=user.pk).first()
    health_profile = None
    if profile is not None:
        health_profile = {
            'date_of_birth': profile.date_of_birth,
            'gender': profile.gender,
            'height_cm': profile.height_cm,
            'weight_kg': profile.weight_kg,
            'blood_group': profile.blood_group,
            'allergies': profile.allergies,
            'medical_conditions': profile.medical_conditions,
            'medications': profile.medications,
            'bmi': profile.bmi,
            'created_at': profile.created_at,
            'updated_at': profile.updated_at,
        }

    return {
        'schema_version': '1.0',
        'exported_at': timezone.now(),
        'account': {
            'email': user.email,
            'full_name': user.full_name,
            'date_joined': user.date_joined,
            'terms_accepted_at': user.terms_accepted_at,
            'privacy_accepted_at': user.privacy_accepted_at,
        },
        'health_profile': health_profile,
        'health_records': list(
            HealthRecord.objects.filter(user_id=user.pk)
            .order_by('recorded_at', 'pk')
            .values(
                'id',
                'record_type',
                'recorded_at',
                'systolic',
                'diastolic',
                'measurement_value',
                'unit',
                'notes',
                'created_at',
                'updated_at',
            )
        ),
        'reports': list(
            HealthReport.objects.filter(user_id=user.pk)
            .order_by('uploaded_at', 'pk')
            .values(
                'id',
                'original_filename',
                'source_format',
                'content_type',
                'status',
                'extraction_method',
                'ocr_used',
                'ocr_reviewed',
                'page_count',
                'uploaded_at',
                'processed_at',
            )
        ),
    }


def personal_data_export_response(user):
    response = JsonResponse(
        build_personal_data_export(user),
        encoder=DjangoJSONEncoder,
        json_dumps_params={'indent': 2},
    )
    response['Content-Disposition'] = (
        'attachment; filename="healthiq-data-export.json"'
    )
    response['Cache-Control'] = 'private, no-store, no-cache, max-age=0, must-revalidate'
    response['Pragma'] = 'no-cache'
    response['Expires'] = '0'
    response['X-Content-Type-Options'] = 'nosniff'
    return response


def _file_to_remove(storage, name, *, required_directory=None):
    if not name:
        return None
    if required_directory and name.split('/', 1)[0] != required_directory:
        raise UnsafeStoragePath('The file is outside its expected storage directory.')
    return storage, name, resolve_storage_path(storage, name)


def delete_user_account(user):
    try:
        with transaction.atomic():
            locked_user = get_user_model().objects.select_for_update().get(pk=user.pk)
            report_files = [
                _file_to_remove(report.file.storage, report.file.name)
                for report in HealthReport.objects.filter(user_id=locked_user.pk)
                .only('pk', 'file')
            ]
            photo = locked_user.profile_photo
            profile_photo = _file_to_remove(
                photo.storage,
                photo.name,
                required_directory='profile_photos',
            ) if photo else None
            files_to_remove = [
                item for item in report_files if item is not None
            ]
            if profile_photo is not None:
                files_to_remove.append(profile_photo)

            for storage, name, path in files_to_remove:
                delete_storage_file(storage, name)

            delete_owner_model_storage(locked_user.pk)
            locked_user.delete()
    except (OSError, UnsafeStoragePath, UnsafeModelStoragePath) as error:
        raise DataDeletionError(
            'Account deletion could not safely remove all associated files.'
        ) from error
    except ObjectDoesNotExist as error:
        raise DataDeletionError(
            'The account is no longer available for deletion.'
        ) from error
