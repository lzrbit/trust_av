"""Regenerate LaTeX table fragments from saved scientific estimates."""
import json
from pathlib import Path
from . import tables_core,tables_extra

def build(workspace):
    root=Path(workspace).resolve()
    tables_core.main(root)
    tables=root/'outputs/presentation/tables';reports=root/'outputs/presentation/reports'
    manifest_path=reports/'supplement_table_manifest.json'
    manifest=json.loads(manifest_path.read_text())
    for number,name,sourcefile,fn in [
        (14,'table_s14_parameter_contrasts.tex','controlled_parameter_paired_contrasts.csv',tables_extra.table14),
        (15,'table_s15_within_person_trust_contrast.tex','within_person_trust_contrast_risk3.csv',tables_extra.table15),
    ]:
        source=root/'outputs/parameters/tables'/sourcefile
        content,audit=fn(tables_extra.rows(source));target=tables/name;target.write_text(content)
        manifest['tables'].append({'number':number,'file':str(target.relative_to(root)),
            'sha256':tables_extra.sha(target),'sources':[{'path':str(source.relative_to(root)),'sha256':tables_extra.sha(source)}],
            'n_display_rows':len(audit),'conversion':'Saved values formatted; no new estimation'})
    family=root/'outputs/parameters/tables'
    for number,name,fn,sourcefiles in [
        (21,'table_s21_change_direction.tex',tables_extra.table21,['scenario_family_direction_classification.csv','scenario_family_rank_relation_transitions.csv']),
        (22,'table_s22_scenario_family_trust.tex',tables_extra.table22,['scenario_family_D_coefficients.csv','scenario_family_D_equality_tests.csv','scenario_family_post_trust_coefficients.csv','scenario_family_post_trust_cross_outcome_contrasts.csv','scenario_family_pooled_refit.csv']),
    ]:
        sources=[family/f for f in sourcefiles]
        content,audit=fn(*[tables_extra.rows(f) for f in sources]);target=tables/name;target.write_text(content)
        manifest['tables'].append({'number':number,'file':str(target.relative_to(root)),
            'sha256':tables_extra.sha(target),'sources':[{'path':str(f.relative_to(root)),'sha256':tables_extra.sha(f)} for f in sources],
            'n_display_rows':len(audit),'conversion':'Saved values formatted; no new estimation'})
    from .tables_parameters import build_tables
    extra=build_tables(root/'outputs/parameter_inference', root/'outputs/presentation')
    for r in extra['tables']:
        r['file']='outputs/presentation/tables/'+r['file']
        r['sources']=[{'path':'outputs/parameter_inference/tables/'+name,'sha256':value} for name,value in extra['input_hashes'].items()]
        manifest['tables'].append(r)
    from . import tables_v10
    ref=root/'outputs/country_reference/tables/country_shape_random_group_reference.csv'
    if not ref.exists():raise SystemExit('Table S23 needs the country-reference stage output: '+str(ref.relative_to(root)))
    content,n=tables_v10.table23(ref);target=tables/'table_s23_country_shape_reference.tex';target.write_text(content)
    manifest['tables'].append({'number':23,'file':str(target.relative_to(root)),'sha256':tables_extra.sha(target),
        'sources':[{'path':str(ref.relative_to(root)),'sha256':tables_extra.sha(ref)}],'n_display_rows':n,
        'conversion':'Saved values formatted; no new estimation'})
    from . import tables_v11
    regional=root/'outputs/regional/tables'
    if not regional.exists():raise SystemExit('The regional tables need the regional stage output: '+str(regional.relative_to(root)))
    for target in tables_v11.build(root):
        manifest['tables'].append({'number':target.stem,'file':str(target.relative_to(root)),'sha256':tables_extra.sha(target),
            'sources':[{'path':str(f.relative_to(root)),'sha256':tables_extra.sha(f)} for f in sorted(regional.glob('*')) if f.is_file()],
            'conversion':'Saved values formatted; no new estimation'})
    edited=tables_v10.apply_text_edits(tables)
    for r in manifest['tables']:
        f=root/r['file']
        if f.name in edited:r.update(sha256=tables_extra.sha(f),conversion=r.get('conversion','')+'; v10 wording (presentation/tables_v10.py)')
    manifest.update(status='pass',output_count=len(manifest['tables']),producer_hashes={p.name:tables_extra.sha(p) for p in sorted(Path(__file__).parent.glob('*tables*.py'))})
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest
