import os
import glob
import rasterio
from rasterio.merge import merge
from rasterio.mask import mask
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject
from rasterio.crs import CRS
import geopandas as gpd
from shapely.geometry import box
import numpy as np
from tqdm import tqdm
import warnings

# 경고 메시지 필터링 (선택사항)
warnings.filterwarnings('ignore', category=rasterio.errors.NotGeoreferencedWarning)


class GeoTIFFProcessor:
    def __init__(self, input_dir, output_dir):
        """
        GeoTIFF 처리 클래스 초기화

        Args:
            input_dir (str): 입력 TIF 파일들이 있는 디렉토리 경로
            output_dir (str): 출력 파일들을 저장할 디렉토리 경로
        """
        self.input_dir = input_dir
        self.output_dir = output_dir

        # 출력 디렉토리 생성
        os.makedirs(output_dir, exist_ok=True)

    def get_tif_files(self):
        """
        입력 디렉토리와 모든 하위 디렉토리에서 TIF 파일 경로 가져오기

        Returns:
            list: TIF 파일 경로 리스트
        """
        tif_files = []

        # 방법 1: glob을 사용한 재귀 검색 (Python 3.5+)
        print(f"'{self.input_dir}' 디렉토리와 모든 하위 디렉토리에서 TIF 파일 검색 중...")

        # .tif 파일 검색 (하위 디렉토리 포함)
        pattern_tif = os.path.join(self.input_dir, "**", "*.tif")
        tif_files.extend(glob.glob(pattern_tif, recursive=True))

        # .tiff 파일도 검색 (하위 디렉토리 포함)
        pattern_tiff = os.path.join(self.input_dir, "**", "*.tiff")
        tif_files.extend(glob.glob(pattern_tiff, recursive=True))

        # 중복 제거 (혹시 같은 파일이 두 번 찾아질 경우)
        tif_files = list(set(tif_files))

        # 디렉토리별 파일 개수 표시
        self.show_directory_structure(tif_files)

        print(f"총 발견된 TIF 파일 수: {len(tif_files)}")
        return sorted(tif_files)

    def show_directory_structure(self, file_list):
        """
        발견된 파일들의 디렉토리 구조 표시

        Args:
            file_list (list): 파일 경로 리스트
        """
        if not file_list:
            print("TIF 파일을 찾을 수 없습니다.")
            return

        # 디렉토리별로 파일 개수 세기
        dir_counts = {}

        for file_path in file_list:
            # 상대 경로로 변환
            rel_path = os.path.relpath(file_path, self.input_dir)
            dir_name = os.path.dirname(rel_path)

            # 최상위 디렉토리인 경우
            if dir_name == '' or dir_name == '.':
                dir_name = '(최상위 디렉토리)'

            if dir_name not in dir_counts:
                dir_counts[dir_name] = []
            dir_counts[dir_name].append(os.path.basename(file_path))

        # 결과 출력
        print("\n📁 발견된 파일들의 디렉토리 구조:")
        for dir_name, files in sorted(dir_counts.items()):
            print(f"  📂 {dir_name}: {len(files)}개 파일")

            # 파일이 5개 이하면 파일명도 표시
            if len(files) <= 5:
                for file_name in sorted(files):
                    print(f"    └── {file_name}")
            else:
                # 파일이 많으면 처음 3개만 표시
                for file_name in sorted(files)[:3]:
                    print(f"    └── {file_name}")
                print(f"    └── ... (외 {len(files) - 3}개)")
        print()

    def check_and_set_crs(self, input_path, output_path, target_crs="EPSG:32748"):
        """
        파일의 좌표계를 확인하고 목표 좌표계로 통일 (단순 설정 방식)

        Args:
            input_path (str): 입력 파일 경로
            output_path (str): 출력 파일 경로
            target_crs (str): 설정할 좌표계 (기본값: UTM 48S WGS84)

        Returns:
            str: 처리된 파일 경로
        """
        try:
            with rasterio.open(input_path) as src:
                src_crs = src.crs
                target_crs_obj = CRS.from_string(target_crs)

                # 좌표계가 없거나, LOCAL_CS인 경우 -> 목표 좌표계로 설정
                if src_crs is None or (src_crs and "LOCAL_CS" in str(src_crs)):
                    if src_crs is None:
                        print(f"파일 {os.path.basename(input_path)}: 좌표계 없음 -> {target_crs}로 설정")
                    else:
                        print(f"파일 {os.path.basename(input_path)}: LOCAL_CS -> {target_crs}로 설정 (재투영 없이)")

                    # 메타데이터 복사 및 좌표계 설정 (재투영 없이)
                    profile = src.profile.copy()
                    profile['crs'] = target_crs_obj

                    # 데이터 읽기 (원본 그대로)
                    data = src.read()

                    # 좌표계만 변경한 파일로 저장
                    with rasterio.open(output_path, 'w', **profile) as dst:
                        dst.write(data)

                    return output_path

                # 이미 목표 좌표계이거나 다른 유효한 좌표계인 경우
                else:
                    print(f"파일 {os.path.basename(input_path)}: 이미 {src_crs} 좌표계 (유지)")
                    return input_path

        except Exception as e:
            print(f"좌표계 설정 중 오류 발생 {input_path}: {str(e)}")
            return input_path

    def downsample_file(self, input_path, output_path, scale_factor=4):
        """
        단일 GeoTIFF 파일을 다운샘플링

        Args:
            input_path (str): 입력 파일 경로
            output_path (str): 출력 파일 경로
            scale_factor (int): 다운샘플링 비율 (5cm->20cm = 4배)
        """
        try:
            with rasterio.open(input_path) as src:
                # 새로운 해상도 계산
                new_width = src.width // scale_factor
                new_height = src.height // scale_factor

                # 새로운 변환 매트릭스 계산
                transform = src.transform * src.transform.scale(
                    (src.width / new_width),
                    (src.height / new_height)
                )

                # 메타데이터 업데이트
                profile = src.profile.copy()
                profile.update({
                    'width': new_width,
                    'height': new_height,
                    'transform': transform
                })

                # 다운샘플링된 데이터 읽기
                data = src.read(
                    out_shape=(src.count, new_height, new_width),
                    resampling=Resampling.bilinear
                )

                # 결과 저장
                with rasterio.open(output_path, 'w', **profile) as dst:
                    dst.write(data)

        except Exception as e:
            print(f"파일 {input_path} 처리 중 오류 발생: {str(e)}")
            return False

        return True

    def process_files_with_crs_check(self, scale_factor=4):
        """
        좌표계 확인 및 다운샘플링을 함께 수행

        Args:
            scale_factor (int): 다운샘플링 비율

        Returns:
            list: 처리된 파일 경로 리스트
        """
        tif_files = self.get_tif_files()
        processed_files = []

        # 좌표계 확인된 파일들을 저장할 디렉토리
        crs_checked_dir = os.path.join(self.output_dir, "crs_checked")
        os.makedirs(crs_checked_dir, exist_ok=True)

        # 다운샘플링된 파일들을 저장할 디렉토리
        downsample_dir = os.path.join(self.output_dir, "downsampled")
        os.makedirs(downsample_dir, exist_ok=True)

        print(f"좌표계 확인 및 다운샘플링 시작 (5cm -> 20cm, 비율: 1/{scale_factor})")

        for tif_file in tqdm(tif_files, desc="파일 처리 진행"):
            filename = os.path.basename(tif_file)

            # 1단계: 좌표계 확인 및 설정
            crs_checked_path = os.path.join(crs_checked_dir, f"crs_{filename}")
            processed_file = self.check_and_set_crs(tif_file, crs_checked_path)

            # 2단계: 다운샘플링
            downsample_output = os.path.join(downsample_dir, f"downsampled_{filename}")

            if self.downsample_file(processed_file, downsample_output, scale_factor):
                processed_files.append(downsample_output)

        print(f"처리 완료: {len(processed_files)}개 파일")
        return processed_files

    def merge_files(self, file_list, output_path):
        """
        여러 GeoTIFF 파일을 하나로 병합

        Args:
            file_list (list): 병합할 파일 경로 리스트
            output_path (str): 병합된 파일의 출력 경로

        Returns:
            str: 병합된 파일 경로 (성공 시) 또는 None (실패 시)
        """
        try:
            print("파일 병합 시작...")

            # 파일들을 열고 병합
            src_files_to_mosaic = []

            for file_path in file_list:
                src = rasterio.open(file_path)
                src_files_to_mosaic.append(src)

            # 병합 수행
            mosaic, out_trans = merge(src_files_to_mosaic)

            # 메타데이터 가져오기 (첫 번째 파일 기준)
            out_meta = src_files_to_mosaic[0].meta.copy()

            # 메타데이터 업데이트
            out_meta.update({
                "driver": "GTiff",
                "height": mosaic.shape[1],
                "width": mosaic.shape[2],
                "transform": out_trans,
                "compress": "lzw"  # 압축 적용으로 파일 크기 줄이기
            })

            # 병합된 파일 저장
            with rasterio.open(output_path, "w", **out_meta) as dest:
                dest.write(mosaic)

            # 파일 닫기
            for src in src_files_to_mosaic:
                src.close()

            print(f"병합 완료: {output_path}")
            return output_path

        except Exception as e:
            print(f"병합 중 오류 발생: {str(e)}")
            return None

    def merge_files_memory_efficient(self, file_list, output_path, batch_size=10):
        """
        메모리 효율적인 파일 병합 (대용량 파일용)

        Args:
            file_list (list): 병합할 파일 경로 리스트
            output_path (str): 병합된 파일의 출력 경로
            batch_size (int): 한 번에 처리할 파일 수 (기본값: 10)

        Returns:
            str: 병합된 파일 경로 (성공 시) 또는 None (실패 시)
        """
        try:
            print(f"메모리 효율적인 파일 병합 시작... (배치 크기: {batch_size})")

            if len(file_list) <= batch_size:
                # 파일 수가 적으면 기본 병합 사용
                return self.merge_files(file_list, output_path)

            # 파일들을 배치로 나누어 처리
            temp_files = []
            temp_dir = os.path.join(self.output_dir, "temp_merge")
            os.makedirs(temp_dir, exist_ok=True)

            print(f"총 {len(file_list)}개 파일을 {batch_size}개씩 나누어 처리...")

            # 1단계: 파일들을 배치별로 병합
            for i in range(0, len(file_list), batch_size):
                batch_files = file_list[i:i + batch_size]
                batch_output = os.path.join(temp_dir, f"batch_{i // batch_size + 1}.tif")

                print(f"배치 {i // batch_size + 1}/{(len(file_list) - 1) // batch_size + 1} 처리 중...")

                if self.merge_files(batch_files, batch_output):
                    temp_files.append(batch_output)
                else:
                    print(f"배치 {i // batch_size + 1} 병합 실패")
                    return None

            # 2단계: 배치들을 최종 병합
            print("배치들을 최종 병합 중...")
            final_result = self.merge_files(temp_files, output_path)

            # 임시 파일들 정리
            print("임시 파일들 정리 중...")
            for temp_file in temp_files:
                try:
                    os.remove(temp_file)
                except:
                    pass

            try:
                os.rmdir(temp_dir)
            except:
                pass

            return final_result

        except Exception as e:
            print(f"메모리 효율적인 병합 중 오류 발생: {str(e)}")
            return None


    def clip_with_raster_mask(self, input_raster_path, mask_raster_path, output_path, use_all_valid=True):
        """
        래스터 마스크를 사용하여 클리핑
        (여러 개의 원형 버퍼가 분산된 형태의 AOI에 적합)

        Args:
            input_raster_path (str): 클리핑할 입력 래스터 경로
            mask_raster_path (str): 마스크 래스터 경로 (AOI TIF 파일)
            output_path (str): 출력 파일 경로
            use_all_valid (bool): True면 nan이 아닌 모든 값을 AOI로 사용 (기본값: True)

        Returns:
            str: 클리핑된 파일 경로 (성공 시) 또는 None (실패 시)
        """
        try:
            print("래스터 마스크를 사용한 클리핑 시작...")

            with rasterio.open(input_raster_path) as src:
                with rasterio.open(mask_raster_path) as mask_src:

                    # 마스크와 입력 래스터의 좌표계가 같은지 확인
                    if src.crs != mask_src.crs:
                        print(f"좌표계 불일치: 입력({src.crs}) vs 마스크({mask_src.crs})")
                        print("마스크를 입력 파일의 좌표계로 변환 중...")

                        # 마스크를 입력 파일과 같은 좌표계로 리프로젝션
                        transform, width, height = calculate_default_transform(
                            mask_src.crs, src.crs, mask_src.width, mask_src.height, *mask_src.bounds)

                        # 리프로젝션된 마스크 생성
                        mask_data_reprojected = np.zeros((height, width), dtype=mask_src.dtypes[0])

                        reproject(
                            source=mask_src.read(1),
                            destination=mask_data_reprojected,
                            src_transform=mask_src.transform,
                            src_crs=mask_src.crs,
                            dst_transform=transform,
                            dst_crs=src.crs,
                            resampling=Resampling.nearest
                        )

                        mask_data = mask_data_reprojected
                        mask_transform = transform

                    else:
                        # 좌표계가 같으면 마스크 데이터 직접 사용
                        mask_data = mask_src.read(1)
                        mask_transform = mask_src.transform

                    # 입력 래스터와 마스크의 해상도/범위를 맞춤
                    print("마스크를 입력 래스터 해상도에 맞춰 리샘플링...")

                    # 마스크를 입력 래스터와 같은 해상도로 리샘플링
                    mask_resampled = np.zeros((src.height, src.width), dtype=mask_data.dtype)

                    reproject(
                        source=mask_data,
                        destination=mask_resampled,
                        src_transform=mask_transform,
                        src_crs=mask_src.crs if src.crs == mask_src.crs else src.crs,
                        dst_transform=src.transform,
                        dst_crs=src.crs,
                        resampling=Resampling.nearest
                    )

                    # 입력 데이터 읽기
                    input_data = src.read()

                    # 마스크 적용 (nan이 아닌 모든 값을 AOI로 사용)
                    if use_all_valid:
                        print("마스크 적용 중... (nan이 아닌 모든 유효한 영역을 AOI로 사용)")

                        # nan인 영역을 찾기 (nan인 곳은 제외, 나머지는 모두 유지)
                        mask_condition = np.isnan(mask_resampled)

                        # 통계 정보
                        valid_pixels = np.sum(~mask_condition)  # nan이 아닌 픽셀 수
                        total_pixels = mask_resampled.size

                        print(f"유효한 데이터 영역: {valid_pixels:,} / {total_pixels:,} 픽셀")

                    else:
                        # 기존 방식 (특정 값만 사용)
                        print(f"마스크 적용 중... (유효 영역 값: {mask_value})")
                        mask_condition = mask_resampled != mask_value
                        valid_pixels = np.sum(mask_resampled == mask_value)
                        total_pixels = mask_resampled.size

                    # 각 밴드에 마스크 적용
                    for band_idx in range(input_data.shape[0]):
                        input_data[band_idx][mask_condition] = src.nodata if src.nodata is not None else 0

                    # 출력 메타데이터 설정
                    out_meta = src.meta.copy()
                    out_meta.update({
                        "compress": "lzw",
                        "nodata": src.nodata if src.nodata is not None else 0
                    })

                    # 결과 저장
                    with rasterio.open(output_path, "w", **out_meta) as dest:
                        dest.write(input_data)

                    # 통계 정보 출력
                    coverage_percent = (valid_pixels / total_pixels) * 100

                    print(f"클리핑 완료: {output_path}")
                    print(f"유효 픽셀: {valid_pixels:,} / {total_pixels:,} ({coverage_percent:.1f}%)")

                    return output_path

        except Exception as e:
            print(f"래스터 마스크 클리핑 중 오류 발생: {str(e)}")
            return None

    def analyze_mask_file(self, mask_path):
        """
        마스크 파일 분석 (디버깅용)

        Args:
            mask_path (str): 마스크 파일 경로
        """
        try:
            with rasterio.open(mask_path) as mask_src:
                mask_data = mask_src.read(1)

                print(f"\n=== 마스크 파일 분석: {os.path.basename(mask_path)} ===")
                print(f"크기: {mask_src.width} x {mask_src.height}")
                print(f"좌표계: {mask_src.crs}")
                print(f"데이터 타입: {mask_src.dtypes[0]}")
                print(f"NoData 값: {mask_src.nodata}")

                # 고유값 분석
                unique_values = np.unique(mask_data)
                print(f"고유 값들: {unique_values}")

                # 각 값의 픽셀 수 계산
                for value in unique_values:
                    count = np.sum(mask_data == value)
                    percent = (count / mask_data.size) * 100
                    print(f"  값 {value}: {count:,} 픽셀 ({percent:.1f}%)")

        except Exception as e:
            print(f"마스크 파일 분석 중 오류: {str(e)}")


def main():
    """
    메인 처리 함수
    """
    # 경로 설정 (사용자 지정 경로)
    input_directory = "data"  # TIF 파일들이 있는 디렉토리
    output_directory = "output"  # 결과 파일들을 저장할 디렉토리
    aoi_mask_file = os.path.join("data", "Rasterized_Landuse.tif")  # AOI 마스크 파일 경로 (원형 버퍼들이 있는 TIF)

    # 처리기 초기화
    processor = GeoTIFFProcessor(input_directory, output_directory)

    try:
        # AOI 마스크 파일 분석 (선택사항)
        if os.path.exists(aoi_mask_file):
            processor.analyze_mask_file(aoi_mask_file)

        # 1단계: 좌표계 확인 및 다운샘플링 (더 강력한 다운샘플링)
        print("\n" + "=" * 60)
        print("1단계: 좌표계 확인 및 다운샘플링")
        print("=" * 60)
        #processed_files = processor.process_files_with_crs_check(scale_factor=4)
        processed_files = processor.process_files_with_crs_check(scale_factor=2)
        # 2022 원?본 파일 해상도 10cm임

        if not processed_files:
            print("처리할 파일이 없습니다.")
            return

        # 2단계: 병합 (일반 방법으로 시도)
        print("\n" + "=" * 60)
        print("2단계: 파일 병합")
        print("=" * 60)
        merged_file = os.path.join(output_directory, "merged_downsampled.tif")
        #merged_result = processor.merge_files(processed_files, merged_file)
        merged_result = processor.merge_files_memory_efficient(processed_files, merged_file, batch_size=5)

        if not merged_result:
            print("파일 병합에 실패했습니다.")
            return

        # 3단계: AOI 래스터 마스크로 클리핑 (nan이 아닌 모든 값 사용)
        print("\n" + "=" * 60)
        print("3단계: AOI 래스터 마스크 클리핑 (유효한 모든 영역 사용)")
        print("=" * 60)

        if os.path.exists(aoi_mask_file):
            # nan이 아닌 모든 유효한 데이터 영역을 AOI로 사용
            clipped_file = os.path.join(output_directory, "final_clipped.tif")
            final_result = processor.clip_with_raster_mask(
                merged_result,
                aoi_mask_file,
                clipped_file,
                use_all_valid=True  # nan이 아닌 모든 값을 AOI로 사용
            )
        else:
            print(f"AOI 마스크 파일을 찾을 수 없습니다: {aoi_mask_file}")
            print("AOI 파일 경로를 확인하세요.")
            return

        if final_result:
            print("\n" + "=" * 60)
            print("처리 완료!")
            print("=" * 60)
            print(f"최종 결과 파일: {final_result}")

            # 파일 크기 정보 출력
            original_size = sum(os.path.getsize(f) for f in processor.get_tif_files())
            final_size = os.path.getsize(final_result)

            print(f"원본 파일 총 크기: {original_size / (1024 ** 3):.2f} GB")
            print(f"최종 파일 크기: {final_size / (1024 ** 2):.2f} MB")
            print(f"크기 감소율: {(1 - final_size / original_size) * 100:.1f}%")
        else:
            print("클리핑에 실패했습니다.")

    except Exception as e:
        print(f"처리 중 오류 발생: {str(e)}")


if __name__ == "__main__":
    main()