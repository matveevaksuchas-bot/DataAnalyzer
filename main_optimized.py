# main_optimized.py
from optimized_data_analyzer import OptimizedDataAnalyzer


def main():
    print("=== Анализ данных (DataAnalyzer) ===")

    analyzer = OptimizedDataAnalyzer(data_size=10000)
    print(f"Сгенерировано случайных значений: {len(analyzer.data)}")

    statistics = analyzer.calculate_statistics()
    print("\nСтатистика:")
    for name, value in statistics.to_dict().items():
        print(f"  {name:>20}: {value:.4f}")

    correlations = analyzer.find_correlations(sample_size=100)
    print(f"\nНайдено корреляций (топ-{len(correlations)}):")
    for item in correlations[:3]:
        print(f"  окна {item['pair']}: r = {item['correlation']:.4f}")

    analyzer.save_results("results.json")
    print("\nРезультаты сохранены в results.json")


if __name__ == "__main__":
    main()
