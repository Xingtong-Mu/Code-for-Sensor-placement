from pressure_layout import Study, NAMES, parser, write_csv

if __name__ == '__main__':
    p = parser('Run all eight baseline comparisons with shared model and forecast statistics.')
    p.add_argument('--all-experiments',action='store_true')
    args = p.parse_args()
    study = Study(args.data,args.output)
    rows = [study.row('Prior only',study.prior)]
    for method in NAMES:
        rows.append(study.comparison(method))
    rows.append(study.row('Proposed',study.test.metrics(study.get_proposed())))
    write_csv(study.output/'main_comparison.csv',rows)
    study.surrogate_experiment()
    if args.all_experiments:
        study.ablation_experiment()
        study.sensitivity_experiment()
