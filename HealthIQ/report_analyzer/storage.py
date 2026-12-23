from pathlib import Path

from django.conf import settings
from django.core.files.storage import FileSystemStorage
from django.utils.deconstruct import deconstructible


@deconstructible
class PrivateReportStorage(FileSystemStorage):
    def __init__(self):
        super().__init__(
            location=Path(settings.BASE_DIR) / 'private_report_uploads',
            file_permissions_mode=0o600,
            directory_permissions_mode=0o700,
        )

    def url(self, name):
        raise ValueError('Private health reports are not accessible through URLs.')
