
from langchain.tools import BaseTool, tool

from utils.awsdatalake import AWSDataLake


class DataLakeToolkit:
    """Encapsulates a single AWSDataLake client and exposes its operations as @tool methods."""

    datalake: AWSDataLake = AWSDataLake()

    def __init__(self, datalake_client: AWSDataLake | None = None):
        if datalake_client is not None:
            DataLakeToolkit.datalake = datalake_client

        self.tools: list[BaseTool] = [
            self.upload_file_tool,
            self.download_file_tool,
            self.copy_file_tool,
            self.move_file_tool,
            self.delete_file_tool,
            self.list_files_tool,
            self.create_directory_tool,
            self.get_file_metadata_tool,
            self.file_exists_tool,
            self.create_bucket_tool,
            self.list_buckets_tool,
        ]
        self.tools_by_name: dict[str, BaseTool] = {t.name: t for t in self.tools}

    @tool
    @staticmethod
    def upload_file_tool(
        local_path: str, bucket: str, destination_path: str, overwrite: bool = False
    ):
        """
        Upload a local file to the specified bucket and destination path in the data lake.

        Parameters:
        - local_path (str): Path to the local file relative to the project root.
        - bucket (str): Name of the target bucket in the data lake.
        - destination_path (str): Key (path) inside the bucket where the file should be uploaded.
        - overwrite (bool, optional): Whether to overwrite if it already exists. Defaults to False.
        """
        return DataLakeToolkit.datalake.upload_file(
            local_path=local_path,
            bucket=bucket,
            destination_path=destination_path,
            overwrite=overwrite,
        )

    @tool
    @staticmethod
    def download_file_tool(bucket: str, source_path: str, local_path: str):
        """
        Download a file from the data lake to a local path.

        Parameters:
        - bucket (str): Name of the bucket containing the file.
        - source_path (str): Key (path) of the file inside the bucket.
        - local_path (str): Local destination path relative to the project root.
        """
        return DataLakeToolkit.datalake.download_file(
            bucket=bucket, source_path=source_path, local_path=local_path
        )

    @tool
    @staticmethod
    def copy_file_tool(
        source_bucket: str,
        source_path: str,
        destination_bucket: str,
        destination_path: str,
        overwrite: bool = False,
    ):
        """
        Copy a file from one location in the data lake to another. The original file is kept.

        Parameters:
        - source_bucket (str): Bucket containing the source file.
        - source_path (str): Key (path) of the source file.
        - destination_bucket (str): Bucket where the copy should be created.
        - destination_path (str): Key (path) for the copy.
        - overwrite (bool, optional): Whether to overwrite the destination if it exists. Defaults to False.
        """
        return DataLakeToolkit.datalake.copy_file(
            source_bucket=source_bucket,
            source_path=source_path,
            destination_bucket=destination_bucket,
            destination_path=destination_path,
            overwrite=overwrite,
        )

    @tool
    @staticmethod
    def move_file_tool(
        source_bucket: str,
        source_path: str,
        destination_bucket: str,
        destination_path: str,
        overwrite: bool = False,
    ):
        """
        Move a file from one location in the data lake to another. Source file is deleted after copy.

        Parameters:
        - source_bucket (str): Bucket containing the source file.
        - source_path (str): Key (path) of the source file.
        - destination_bucket (str): Bucket where the file should be moved.
        - destination_path (str): Key (path) of the new location.
        - overwrite (bool, optional): Whether to overwrite the destination if it exists. Defaults to False.
        """
        return DataLakeToolkit.datalake.move_file(
            source_bucket=source_bucket,
            source_path=source_path,
            destination_bucket=destination_bucket,
            destination_path=destination_path,
            overwrite=overwrite,
        )

    @tool
    @staticmethod
    def delete_file_tool(bucket: str, path: str):
        """
        Permanently delete a file from a bucket in the data lake.

        Parameters:
        - bucket (str): Name of the bucket containing the file.
        - path (str): Key (path) of the file to delete.
        """
        return DataLakeToolkit.datalake.delete_file(bucket=bucket, path=path)

    @tool
    @staticmethod
    def list_files_tool(bucket: str, path: str = "", recursive: bool = True):
        """
        List files stored under a prefix (folder) in a bucket.

        Parameters:
        - bucket (str): Name of the bucket to list.
        - path (str, optional): Prefix (folder) to list. Empty string lists the whole bucket. Defaults to "".
        - recursive (bool, optional): Include files in nested folders. Defaults to True.
        """
        return DataLakeToolkit.datalake.list_files(
            bucket=bucket, path=path, recursive=recursive
        )

    @tool
    @staticmethod
    def create_directory_tool(bucket: str, path: str):
        """
        Create a directory (folder) in a bucket. A trailing slash is added automatically.

        Parameters:
        - bucket (str): Name of the bucket where the directory should be created.
        - path (str): Path of the directory to create.
        """
        return DataLakeToolkit.datalake.create_directory(bucket=bucket, path=path)

    @tool
    @staticmethod
    def get_file_metadata_tool(bucket: str, path: str):
        """
        Get metadata (size, content type, last modified date, etc.) of a file in a bucket.

        Parameters:
        - bucket (str): Name of the bucket containing the file.
        - path (str): Key (path) of the file.
        """
        return DataLakeToolkit.datalake.get_file_metadata(bucket=bucket, path=path)

    @tool
    @staticmethod
    def file_exists_tool(bucket: str, path: str):
        """
        Check whether a file exists in a bucket.

        Parameters:
        - bucket (str): Name of the bucket to check.
        - path (str): Key (path) of the file to check.
        """
        return DataLakeToolkit.datalake.file_exists(bucket=bucket, path=path)

    @tool
    @staticmethod
    def create_bucket_tool(name: str):
        """
        Create a new bucket in the data lake. Bucket names must be globally unique in AWS.

        Parameters:
        - name (str): Name of the bucket to create.
        """
        return DataLakeToolkit.datalake.create_bucket(name=name)

    @tool
    @staticmethod
    def list_buckets_tool():
        """List all buckets available in the data lake account. Takes no parameters."""
        return DataLakeToolkit.datalake.list_buckets()

